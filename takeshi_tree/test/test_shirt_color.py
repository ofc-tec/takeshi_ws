"""Test service requests, timeouts and runtime speech binding."""

import json
from pathlib import Path
from unittest.mock import Mock
from concurrent.futures import Future

from py_trees.common import Status
import pytest
from takeshi_vlm.srv import AskImage

from takeshi_tree.plan_to_bt import build_gpsr_tree, prepare_gpsr_plan


@pytest.fixture
def plan():
    return json.loads((Path(__file__).parents[1] / 'examples/gpsr_shirt_color.json').read_text())


@pytest.mark.parametrize('result,report', [
    ('Blue.', 'The shirt is blue.'),
    ('grey', 'The shirt is gray.'),
    ('red or blue', 'I could not tell the shirt color.'),
    ('unknown', 'I could not tell the shirt color.'),
])
def test_camera_report(plan, result, report):
    node = Mock()
    read, say = build_gpsr_tree(plan, node).children
    client = node.create_client.return_value
    future = Future()
    client.call_async.return_value = future
    read.tick_once()
    assert read.status == Status.RUNNING
    assert not read.bb.exists('shirt_color')
    request = client.call_async.call_args.args[0]
    assert request.require_single_person and 'shirt' in request.question
    assert not request.image.data
    future.set_result(AskImage.Response(success=True, answer=result))
    read.tick_once()
    assert read.status == Status.SUCCESS
    assert say.render() == report
    client.call_async.return_value = Future()
    read.tick_once()
    assert not read.bb.exists('shirt_report')
    read.deadline = 0
    read.tick_once()
    assert read.status == Status.FAILURE
    assert client.call_async.return_value.cancelled()


def test_service_error(plan):
    node = Mock()
    read = build_gpsr_tree(plan, node).children[0]
    node.create_client.return_value.call_async.return_value.result.return_value = (
        AskImage.Response(success=False, error='No camera')
    )
    read.tick_once()
    assert read.status == Status.FAILURE
    assert not read.bb.exists('shirt_color')


def test_no_stale_report(plan):
    with pytest.raises(ValueError, match='shirt_report'):
        prepare_gpsr_plan({'steps': plan['steps'][1:]}, Mock())
