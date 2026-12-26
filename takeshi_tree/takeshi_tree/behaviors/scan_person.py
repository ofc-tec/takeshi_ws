"""Observe one visible person, keeping optional evidence separate from identity."""

from collections import deque
from math import isfinite
import re
from time import monotonic

import py_trees
from py_trees.common import Access, Status
from rclpy.qos import qos_profile_sensor_data
from robotino_interfaces.srv import FaceRecog, PoseDetect
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformException
from takeshi_tree.behaviors.person_target import clothing_crop, project, select_pose
from takeshi_vlm.srv import AskImage

from takeshi_tree.behaviors.classify_pose import LABELS
from takeshi_tree.pose_classifier import classify
from takeshi_tree.shirt_color import COLORS, normalize_color


QUESTION = (
    'What is the person wearing on their upper body? Reply with only the main color '
    'and garment type, for example blue shirt. Choose shirt, t-shirt, blouse, '
    'sweater, hoodie, jacket, coat, dress or top. If unclear reply unknown.'
)
GARMENTS = {'shirt', 't-shirt', 'blouse', 'sweater', 'hoodie', 'jacket', 'coat', 'dress', 'top'}
FIELDS = ('person_report', 'face_id', 'posture', 'gestures', 'top_color', 'top_type')


def clothing(text):
    text = text.lower().replace('t-shirt', 'tshirt').replace('t shirt', 'tshirt')
    words = re.findall(r'[a-z]+', text)
    if set(words) & {'no', 'not', 'unknown', 'unclear', 'cannot'}:
        return None, None
    colors = {normalize_color(w) for w in words if w in COLORS or w == 'grey'}
    types = {('t-shirt' if w == 'tshirt' else w) for w in words} & GARMENTS
    return (next(iter(colors)) if len(colors) == 1 else None,
            next(iter(types)) if len(types) == 1 else None)


def identify(face, pose, index=0):
    """Only accept a unique face box enclosing the selected nose."""
    if face is None or not (len(face.name_response) == len(face.confidence)
                            == len(face.bounding_boxes)):
        return None, None
    x, y = pose.keypoints[index*34:index*34+2]
    if not (isfinite(x) and isfinite(y) and x > 0 and y > 0):
        return None, None
    matches = []
    for name, confidence, box in zip(face.name_response, face.confidence, face.bounding_boxes):
        center = box.center.position
        if abs(x-center.x) < box.size_x/2 and abs(y-center.y) < box.size_y/2:
            matches.append((name.strip(), confidence))
    if len(matches) == 1:
        name, confidence = matches[0]
        if name and name.casefold() != 'unknown' and 0 < confidence <= 1:
            return name, confidence
    return None, None


class ScanPerson(py_trees.behaviour.Behaviour):
    """Pose is required. Face recognition and clothing are best effort."""

    def __init__(self, node, *, use_face=True, use_clothing=True):
        super().__init__('ScanPerson')
        self.node = node
        self.bb = self.attach_blackboard_client()
        for key in ('person_scan', *FIELDS):
            self.bb.register_key(key, Access.WRITE)
        self.clients = {
            'pose': node.create_client(PoseDetect, '/pose_detect'),
        }
        if use_face:
            self.clients['face'] = node.create_client(FaceRecog, '/face_recog')
        if use_clothing:
            self.clients['vlm'] = node.create_client(AskImage, '/vlm/ask_image')
        # Keep recent frames while the pose server processes its snapshot.
        self.frames = deque(maxlen=12)
        self.sub = self.info_sub = self.target = None
        self.pending = {}

    def initialise(self):
        for key in ('person_scan', *FIELDS):
            self.bb.unset(key)
        self.people_count = None
        self.unmatched = False
        self.info = None
        if self.target is not None:
            self.info_sub = self.node.create_subscription(
                CameraInfo, '/head_rgbd_sensor/depth_registered/camera_info',
                lambda info: setattr(self, 'info', info), qos_profile_sensor_data,
            )
        self.person = self.pose = self.face = None
        self.top = (None, None)
        self.deadline = monotonic() + 30
        self.sub = self.node.create_subscription(
            Image, '/head_rgbd_sensor/rgb/image_raw', self.frames.append, qos_profile_sensor_data,
        )

    def release_camera(self):
        if self.sub is not None:
            self.node.destroy_subscription(self.sub)
            self.sub = None
        if self.info_sub is not None:
            self.node.destroy_subscription(self.info_sub)
            self.info_sub = None
        self.frames.clear()

    def optional(self, key, request, timeout):
        try:
            if self.clients[key].service_is_ready():
                self.pending[key] = (self.clients[key].call_async(request), monotonic() + timeout)
        except Exception as exc:
            self.node.get_logger().warning(f'ScanPerson {key}: {exc}')

    def update(self):
        try:
            if self.person is None:
                if monotonic() >= self.deadline:
                    raise TimeoutError('Missing fresh RGB, camera calibration, pose or stamped TF')
                if 'pose' not in self.pending:
                    if self.target is not None and self.info is None:
                        return Status.RUNNING
                    if not self.frames or not self.clients['pose'].service_is_ready():
                        return Status.RUNNING
                    self.first_stamp = self.frames[0].header.stamp
                    req = PoseDetect.Request(min_confidence=0.4, want_3d=False)
                    self.pending['pose'] = (self.clients['pose'].call_async(req), self.deadline)
                    if 'face' in self.clients:
                        self.optional('face', FaceRecog.Request(), 8)
                    return Status.RUNNING
                future, _ = self.pending['pose']
                if not future.done():
                    return Status.RUNNING
                self.pose = future.result()
                stamp = self.pose.header.stamp
                if ((stamp.sec, stamp.nanosec) <
                        (self.first_stamp.sec, self.first_stamp.nanosec)):
                    raise ValueError('Pose predates the current scan')
                people = classify(self.pose)
                self.people_count = len(people)
                if self.target is not None:
                    try:
                        pixel = project(self.tf, self.target, self.info, stamp)
                    except TransformException:
                        # Retain the same pose response until stamped TF arrives.
                        return Status.RUNNING
                    index = select_pose(self.pose, pixel)
                    if index is None:
                        self.unmatched = True
                        return Status.FAILURE
                    self.person = people[index]
                elif len(people) != 1:
                    raise ValueError(f'Expected one visible person, detected {len(people)}')
                else:
                    self.person = people[0]
                del self.pending['pose']
                frame = next((f for f in self.frames if f.header == self.pose.header), None)
                self.release_camera()
                if frame is not None and self.target is not None and 'vlm' in self.clients:
                    frame = clothing_crop(frame, self.pose, self.person.index)
                if 'vlm' in self.clients and frame is not None and (stamp.sec or stamp.nanosec):
                    self.optional('vlm', AskImage.Request(
                        image=frame, question=QUESTION, require_single_person=self.target is None,
                    ), 120)
                elif 'vlm' in self.clients:
                    self.node.get_logger().warning('No matching RGB frame for clothing')

            for key, (future, deadline) in list(self.pending.items()):
                if not future.done() and monotonic() < deadline:
                    continue
                del self.pending[key]
                try:
                    if not future.done():
                        future.cancel()
                        raise TimeoutError('service timeout')
                    response = future.result()
                    if key == 'face':
                        self.face = response
                    elif response.success:
                        self.top = clothing(response.answer)
                    else:
                        raise ValueError(response.error)
                except Exception as exc:
                    self.node.get_logger().warning(f'ScanPerson {key}: {exc}')
            if self.pending:
                return Status.RUNNING
            self.publish()
            return Status.SUCCESS
        except Exception as exc:
            self.node.get_logger().error(f'ScanPerson failed: {exc}')
            return Status.FAILURE

    def publish(self):
        name, confidence = identify(self.face, self.pose, self.person.index)
        posture = self.person.posture
        # A raised wrist in a still image does not establish waving motion.
        gestures = [g for g in self.person.gestures if g != 'waving']
        color, garment = self.top
        self.bb.person_scan = {
            'face_id': name, 'face_confidence': confidence, 'posture': posture,
            'gestures': gestures, 'clothing': {'top_color': color, 'top_type': garment},
        }
        self.bb.face_id = name or 'unknown'
        self.bb.posture = LABELS.get(posture, 'unknown')
        self.bb.gestures = ' and '.join(LABELS[g] for g in gestures) or 'unknown'
        self.bb.top_color = color or 'unknown'
        self.bb.top_type = garment or 'unknown'
        details = []
        if posture:
            details.append(self.bb.posture)
        if gestures:
            details.append(self.bb.gestures)
        if garment or color:
            outfit = ' '.join(filter(None, (color, garment or 'top')))
            article = 'an' if outfit[0] in 'aeiou' else 'a'
            details.append(f'wearing {article} {outfit}')
        subject = name or 'The person'
        self.bb.person_report = (subject + ' is ' + ' and '.join(details) + '.'
                                 if details else f'I see {name or "one person"}.')

    def terminate(self, new_status):
        self.release_camera()
        for future, _ in self.pending.values():
            if not future.done():
                future.cancel()
        self.pending.clear()
        self.face = self.pose = None

    def shutdown(self):
        self.terminate(Status.INVALID)
        for client in self.clients.values():
            self.node.destroy_client(client)
        self.clients.clear()
