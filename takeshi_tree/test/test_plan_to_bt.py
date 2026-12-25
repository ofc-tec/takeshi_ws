"""Test GPSR plan validation and assembly without a running ROS graph."""

import json
from pathlib import Path
from unittest.mock import Mock

import py_trees
import pytest
from takeshi_utils import nav_utils, tf_utils

from takeshi_tree.behaviors import move_to_named_pose, navigate_to_known_location
from takeshi_tree import skill_registry
from takeshi_tree.plan_factory import build_plan_tree
from takeshi_tree.plan_to_bt import build_gpsr_tree
from takeshi_tree.skill_registry import SKILL_REGISTRY, Skill, skill_arguments
from takeshi_tree.trees import grasping_tree


@pytest.fixture
def node(monkeypatch):
    """Provide known locations and stub the navigation action client."""
    action_client = Mock()
    monkeypatch.setattr(move_to_named_pose, 'ActionClient', Mock())
    for resource in ('Buffer', 'TransformListener', 'TransformBroadcaster'):
        monkeypatch.setattr(tf_utils, resource, Mock())
    monkeypatch.setattr(nav_utils, 'ActionClient', action_client)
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
    drive.base.client.send_goal_async.assert_not_called()


def test_arm_failure_prevents_navigation(node):
    """Stop navigation if the arm cannot reach its go pose."""
    root = build_gpsr_tree({'steps': [navigation_step('living_room')]}, node)
    move_to_named_pose.ActionClient.return_value.wait_for_server.return_value = False
    root.tick_once()
    assert root.status == py_trees.common.Status.FAILURE
    nav_utils.ActionClient.return_value.server_is_ready.assert_not_called()


def test_spoken_location_resolves_to_configured_id(node):
    """Resolve planner output without changing the original plan."""
    step = navigation_step('Living Room')
    root = build_gpsr_tree({'steps': [step]}, node)
    assert root.children[0].children[1].location_name == 'living_room'
    assert step['args']['location'] == 'Living Room'


def test_multiple_navigation_steps_preserve_order(node):
    """Keep the supplied order, including repeated locations."""
    locations = ['living_room', 'origin', 'living_room']
    root = build_gpsr_tree({'steps': [navigation_step(loc) for loc in locations]}, node)
    assert [child.children[1].location_name for child in root.children] == locations


def test_registering_a_skill_extends_compiler_and_planner(node, monkeypatch):
    """A registry entry is sufficient to add a behavior to the converter."""
    def prepare_example(_context, label):
        return lambda: py_trees.behaviours.Success(name=label)

    monkeypatch.setitem(SKILL_REGISTRY, 'example', Skill(prepare_example))
    root = build_gpsr_tree({'steps': [
        {'action': 'example', 'args': {'label': 'Example'}},
    ]}, node)
    assert [child.name for child in root.children] == ['Example']
    assert skill_arguments()['example'] == ['label']


def test_generic_factory_accepts_unrelated_registry_and_context():
    """Compile a plan with no GPSR registry, context, or ROS node."""
    skill = Mock()
    skill.prepare.side_effect = lambda args, prefix: (
        lambda: py_trees.behaviours.Success(name=prefix + args['label'])
    )
    tree = build_plan_tree(
        {'steps': [{'action': 'example', 'args': {'label': 'task'}}]},
        {'example': skill}, 'toy ', name='Example',
    )
    assert tree.name == 'Example'
    assert tree.children[0].name == 'toy task'


def test_grasp_registers_named_target_and_builds_after_validation(node, monkeypatch):
    """Advertise grasp and pass its target to the existing subtree builder."""
    grasp = Mock(side_effect=lambda *_args, **_kwargs: py_trees.behaviours.Success(name='Grasping'))
    monkeypatch.setattr(skill_registry, 'create_grasping_subtree', grasp)
    pickup = {'action': 'grasp', 'args': {'object': 'cup'}}

    with pytest.raises(ValueError, match='GPSR step 2'):
        build_gpsr_tree({'steps': [pickup, navigation_step('unknown')]}, node)
    grasp.assert_not_called()

    tree = build_gpsr_tree({'steps': [navigation_step('living_room'), pickup]}, node)
    assert [child.name for child in tree.children] == ['NavigateTo_living_room', 'Grasping']
    grasp.assert_called_once_with(node, target_object='cup')
    assert skill_arguments()['grasp'] == ['object']


def test_grasp_subtrees_use_independent_targets_and_reuse_parameters(node, monkeypatch):
    """Build two plan grasps and the standalone subtree on one node."""
    parameters = {'target_object': Mock(value='bottle')}

    def declare(name, default):
        assert name not in parameters
        parameters[name] = Mock(value=default)
        return parameters[name]

    node.has_parameter.side_effect = parameters.__contains__
    node.get_parameter.side_effect = parameters.__getitem__
    node.declare_parameter.side_effect = declare
    for name in (
        'MoveHead', 'YoloDetectBehaviour', 'ComputePregrasp',
        'MoveToPose', 'MoveGripper', 'SetJointValues', 'MoveToNamedPose',
    ):
        monkeypatch.setattr(
            grasping_tree, name,
            Mock(side_effect=lambda *_args, **_kwargs: py_trees.behaviours.Success(name='Stub')),
        )

    targets = [
        grasping_tree.create_grasping_subtree(node, target_object='cup').children[1].target_object,
        grasping_tree.create_grasping_subtree(node, target_object='apple').children[1].target_object,
        grasping_tree.create_grasping_subtree(node).children[1].target_object,
    ]
    assert targets == ['cup', 'apple', 'bottle']


@pytest.mark.parametrize(
    ('step', 'diagnostic'),
    [
        ({'action': 'unknown_skill', 'args': {}}, "unsupported action 'unknown_skill'"),
        ({'action': 'grasp', 'args': {'object': 'any'}}, 'requires a named object'),
        ({'action': 'report_results', 'args': {}}, 'requires an observation'),
        ({'action': [], 'args': {}}, 'unsupported action'),
        ({'action': 'navigate_to', 'args': {}}, "missing a required argument: 'location'"),
        (
            {'action': 'navigate_to', 'args': {'location': 'origin', 'extra': True}},
            "unexpected keyword argument 'extra'",
        ),
        (navigation_step('gpsr_instruction_point'), 'unknown navigation location'),
        (navigation_step('unknown room'), 'unknown navigation location'),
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
    nav_utils.ActionClient.assert_not_called()
    node.create_publisher.assert_not_called()
    node.create_subscription.assert_not_called()


def test_invalid_pose_prevents_all_construction(node):
    node.known_locations['origin']['x'] = float('nan')
    with pytest.raises(ValueError, match="GPSR step 2.*Invalid navigation pose for 'origin'"):
        build_gpsr_tree({'steps': [navigation_step('living_room'), navigation_step('origin')]}, node)
    move_to_named_pose.ActionClient.assert_not_called()
    nav_utils.ActionClient.assert_not_called()


@pytest.mark.parametrize('plan', [None, [], {}, {'steps': []}, {'steps': {}}])
def test_empty_or_malformed_plan(node, plan):
    """Reject plans without a usable steps array."""
    with pytest.raises(ValueError, match='GPSR plan'):
        build_gpsr_tree(plan, node)


def test_guide_person(node, monkeypatch):
    """Guide from the pickup point with one search and a spoken invitation."""
    monkeypatch.setattr("takeshi_tree.behaviors.move_head.ActionClient", Mock())
    assert skill_arguments()['guide_person'] == ['destination', 'top_color']
    root = build_gpsr_tree({'steps': [
        navigation_step('origin'),
        {'action': 'guide_person', 'args': {'destination': 'Living Room'}},
    ]}, node)
    pickup, guide = root.children
    assert pickup.name == 'NavigateTo_origin'
    assert guide.memory
    search, approach, invitation, navigation = guide.children
    assert search.name == 'FindPerson'
    assert isinstance(approach, skill_registry.ApproachPerson)
    assert invitation.template == 'Please follow me.'
    assert navigation.name == 'NavigateTo_living_room'


def test_guide_rejects_unknown_destination(node):
    """Reject an invalid destination before starting the search."""
    with pytest.raises(ValueError, match='unknown navigation location'):
        build_gpsr_tree({'steps': [
            {'action': 'guide_person', 'args': {'destination': 'unknown'}},
        ]}, node)


@pytest.mark.parametrize('color,allowed', [('white', True), ('blue', False), ('unknown', False)])
def test_white_shirt_escort(node, monkeypatch, color, allowed):
    """Only a confirmed color match may advance to approach."""
    monkeypatch.setattr('takeshi_tree.behaviors.move_head.ActionClient', Mock())
    node.known_locations['kitchen'] = {'x': 2, 'y': 1}
    root = build_gpsr_tree({'steps': [
        navigation_step('kitchen'),
        {'action': 'guide_person', 'args': {'destination': 'living_room', 'top_color': 'white'}},
    ]}, node)
    search, localized, inspect, check, approach, invite, drive = root.children[1].children
    assert search.name == 'FindPerson'
    assert isinstance(inspect, skill_registry.GetShirtColor)
    assert isinstance(approach, skill_registry.ApproachPerson)
    assert drive.name == 'NavigateTo_living_room'
    inspect.bb.shirt_color = color
    check.tick_once()
    assert (check.status == py_trees.common.Status.SUCCESS) == allowed
    inspect.bb.unset('shirt_color')
