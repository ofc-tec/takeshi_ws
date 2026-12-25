"""Single-person association and partial observations without hardware."""

from concurrent.futures import Future
import json
from pathlib import Path
from unittest.mock import Mock

from py_trees.common import Status
import pytest
from robotino_interfaces.srv import FaceRecog, PoseDetect
from sensor_msgs.msg import Image
from takeshi_vlm.srv import AskImage
from vision_msgs.msg import BoundingBox2D

from takeshi_tree.plan_to_bt import build_gpsr_tree, prepare_gpsr_plan


@pytest.fixture
def scene():
    node = Mock()
    plan = json.loads((Path(__file__).parents[1] / 'examples/gpsr_scan_person.json').read_text())
    with pytest.raises(ValueError, match='person_report'):
        prepare_gpsr_plan({'steps': plan['steps'][1:]}, node)
    node.create_client.side_effect = lambda *args: Mock()
    scan, say = build_gpsr_tree(plan, node).children
    futures = {}
    for key, client in scan.clients.items():
        futures[key] = Future()
        client.call_async.return_value = futures[key]
    frame = Image(width=1, height=1, encoding='rgb8', step=3, data=[1, 2, 3])
    frame.header.stamp.sec = 5
    scan.tick_once()
    node.create_subscription.call_args.args[2](frame)
    xy = [0.] * 34
    for index, height in [(0, 20), (6, 40), (8, 20), (10, 10), (12, 80), (14, 120), (16, 160)]:
        xy[2*index:2*index+2] = [50., float(height)]
    pose = PoseDetect.Response(success=True, num_people=1, keypoints=xy)
    pose.header.stamp.sec = 5
    box = BoundingBox2D(size_x=30., size_y=30.)
    box.center.position.x, box.center.position.y = 50., 20.
    face = FaceRecog.Response(name_response=['Ana'], confidence=[0.8], bounding_boxes=[box])
    yield scan, say, futures, frame, pose, face
    scan.shutdown()


def test_full_scan(scene):
    scan, say, futures, frame, pose, face = scene
    scan.tick_once()
    futures['pose'].set_result(pose)
    futures['face'].set_result(face)
    scan.tick_once()
    assert scan.status == Status.RUNNING
    request = scan.clients['vlm'].call_async.call_args.args[0]
    assert request.image == frame and request.require_single_person
    futures['vlm'].set_result(AskImage.Response(success=True, answer='Blue T-shirt.'))
    scan.tick_once()
    assert scan.status == Status.SUCCESS
    assert scan.bb.person_scan == {
        'face_id': 'Ana', 'face_confidence': pytest.approx(0.8), 'posture': 'standing',
        'gestures': ['raising_right_arm'],
        'clothing': {'top_type': 't-shirt', 'top_color': 'blue'},
    }
    assert 'Ana is standing' in say.render() and 'blue t-shirt' in say.render()
    scan.tick_once()
    assert not scan.bb.exists('person_scan')
    assert not scan.bb.exists('face_id')


@pytest.mark.parametrize('count', [0, 2])
def test_ambiguous_scene(scene, count):
    scan, _, futures, _, pose, _ = scene
    scan.tick_once()
    pose.num_people = count
    pose.keypoints = list(pose.keypoints) * count
    futures['pose'].set_result(pose)
    scan.tick_once()
    assert scan.status == Status.FAILURE
    assert futures['face'].cancelled()
    scan.clients['vlm'].call_async.assert_not_called()


def test_mismatch(scene):
    scan, say, futures, _, pose, face = scene
    scan.tick_once()
    face.bounding_boxes[0].center.position.x = 400.
    pose.header.stamp.sec = 6
    futures['pose'].set_result(pose)
    futures['face'].set_result(face)
    scan.tick_once()
    assert scan.status == Status.SUCCESS
    assert scan.bb.person_scan['face_id'] is None
    assert 'Ana' not in say.render()
    assert scan.bb.top_color == 'unknown'
    scan.clients['vlm'].call_async.assert_not_called()


def test_missing_optional_services(scene):
    scan, _, futures, _, pose, _ = scene
    scan.clients['face'].service_is_ready.return_value = False
    scan.tick_once()
    futures['pose'].set_result(pose)
    futures['vlm'].set_exception(RuntimeError('offline'))
    scan.tick_once()
    assert scan.status == Status.SUCCESS
    assert scan.bb.posture == 'standing'
    assert scan.bb.face_id == scan.bb.top_color == 'unknown'


def test_stale_pose(scene):
    scan, _, futures, _, pose, _ = scene
    scan.tick_once()
    pose.header.stamp.sec = 4
    futures['pose'].set_result(pose)
    scan.tick_once()
    assert scan.status == Status.FAILURE
    assert not scan.bb.exists('person_scan')
