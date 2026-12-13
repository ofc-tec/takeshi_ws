"""Test GPSR plan validation and assembly without a running ROS graph."""

import json
from pathlib import Path
from unittest.mock import Mock

import py_trees
import pytest

from takeshi_tree.behaviors import move_to_named_pose, navigate_to_known_location
from takeshi_tree.plan_to_bt import build_gpsr_tree


@pytest.fixture
def node(monkeypatch):
    """Provide known locations and stub the navigation action client."""
    action_client = Mock()
    monkeypatch.setattr(move_to_named_pose, 'ActionClient', Mock())
    monkeypatch.setattr(navigate_to_known_location, 'ActionClient', action_client)
    return Mock(known_locations={'living_room': {'x': 1, 'y': 0}, 'origin': {'x': 0, 'y': 0}})


def navigation_step(location):
    """Return a GPSR navigation step."""
    return {'action': 'navigate_to', 'args': {'location': location}}


def test_example_plan(node):
    """Build the single-step example with the real navigation behavior."""
    example = Path(__file__).resolve().parents[1] / 'examples' / 'gpsr_navigation.json'
    plan = json.loads(example.read_text(encoding='utf-8'))
    root = build_gpsr_tree(plan, node)

    assert isinstance(root, py_trees.composites.Sequence)
    assert root.name == 'GPSR'
    assert root.memory is True
    navigation, = root.children
    assert navigation.name == 'NavigateTo_living_room'
    assert navigation.memory is True
    arm, drive = navigation.children
    assert isinstance(arm, move_to_named_pose.MoveToNamedPose)
    assert arm.node is node and arm.group == 'arm' and arm.target == 'go'
    assert isinstance(drive, navigate_to_known_location.NavToKnownLocation)
    assert drive.node is node and drive.location_name == 'living_room'
    assert drive.status == py_trees.common.Status.INVALID
    drive._client.send_goal_async.assert_not_called()


def test_arm_failure_prevents_navigation(node):
    """Stop navigation if the arm cannot reach its go pose."""
    root = build_gpsr_tree({'steps': [navigation_step('living_room')]}, node)
    move_to_named_pose.ActionClient.return_value.wait_for_server.return_value = False
    root.tick_once()
    assert root.status == py_trees.common.Status.FAILURE
    navigate_to_known_location.ActionClient.return_value.wait_for_server.assert_not_called()


def test_multiple_navigation_steps_preserve_order(node):
    """Keep the supplied order, including repeated locations."""
    locations = ['living_room', 'origin', 'living_room']
    root = build_gpsr_tree({'steps': [navigation_step(loc) for loc in locations]}, node)
    assert [child.children[1].location_name for child in root.children] == locations


@pytest.mark.parametrize(
    ('step', 'diagnostic'),
    [
        ({'action': 'unknown_skill', 'args': {}}, "unsupported action 'unknown_skill'"),
        ({'action': [], 'args': {}}, 'unsupported action'),
        ({'action': 'navigate_to', 'args': {}}, "missing a required argument: 'location'"),
        (
            {'action': 'navigate_to', 'args': {'location': 'origin', 'extra': True}},
            "unexpected keyword argument 'extra'",
        ),
        (navigation_step('gpsr_instruction_point'), 'unknown navigation location'),
        (navigation_step([]), 'unknown navigation location'),
        ({'action': 'navigate_to'}, "'args' must be an object"),
        (None, 'must be an object'),
    ],
)
def test_invalid_step_prevents_all_construction(node, step, diagnostic):
    """Reject a bad later step before allocating ROS resources for earlier steps."""
    with pytest.raises(ValueError, match=f'GPSR step 2.*{diagnostic}'):
        build_gpsr_tree({'steps': [navigation_step('living_room'), step]}, node)
    move_to_named_pose.ActionClient.assert_not_called()
    navigate_to_known_location.ActionClient.assert_not_called()
    node.create_publisher.assert_not_called()
    node.create_subscription.assert_not_called()


@pytest.mark.parametrize('plan', [None, [], {}, {'steps': []}, {'steps': {}}])
def test_empty_or_malformed_plan(node, plan):
    """Reject plans without a usable steps array."""
    with pytest.raises(ValueError, match='GPSR plan'):
        build_gpsr_tree(plan, node)
