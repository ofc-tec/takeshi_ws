"""Exercise the GPSR plan execution lifecycle without a running ROS graph."""

import json
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import py_trees
from py_trees.common import Status
import pytest
from std_msgs.msg import String

from takeshi_tree.behaviors.execute_gpsr_plan import ExecuteGpsrPlan
from takeshi_tree import skill_registry
from takeshi_tree.skill_registry import SKILL_REGISTRY, Skill
from takeshi_tree.trees import gpsr


class TestSkill(py_trees.behaviour.Behaviour):
    """Record lifecycle calls and return a status controlled by the test."""

    __test__ = False

    def __init__(self):
        super().__init__("TestSkill")
        self.setup = Mock()
        self.on_update = Mock(return_value=Status.RUNNING)
        self.terminate = Mock()
        self.shutdown = Mock()

    def update(self):
        return self.on_update()


@pytest.fixture
def execution(monkeypatch):
    """Use the real plan factory with a controllable navigation builder."""
    node = Mock(known_locations={
        "living_room": {"x": 1, "y": 0}, "gpsr_instruction_point": {"x": 0, "y": 0},
    })
    children = []

    def record_child(node, location):
        child = TestSkill()
        children.append(child)
        return child

    builder = Mock(side_effect=record_child)

    def build_navigation(node, location, *, pose):
        return builder(node, location)

    monkeypatch.setattr(skill_registry, "create_navigation", build_navigation)
    behaviour = ExecuteGpsrPlan(node)
    try:
        yield behaviour, builder, children
    finally:
        behaviour.shutdown()
        py_trees.blackboard.Blackboard.unset("gpsr_plan_json")


def navigation_step(location="living_room"):
    """Create a plan step with the real registry's argument shape."""
    return {"action": "navigate_to", "args": {"location": location}}


def set_plan(*steps):
    """Write a JSON plan as the planner behavior would."""
    py_trees.blackboard.Blackboard.set("gpsr_plan_json", json.dumps({"steps": steps}))


def test_executes_one_tick_at_a_time(execution):
    behaviour, _, children = execution
    set_plan(navigation_step(), navigation_step("gpsr_instruction_point"))

    behaviour.tick_once()
    first, second = children
    first.setup.assert_called_once_with(node=behaviour.node)
    second.setup.assert_called_once_with(node=behaviour.node)
    first.on_update.assert_called_once()
    second.on_update.assert_not_called()
    assert behaviour.status == Status.RUNNING

    first.on_update.return_value = Status.SUCCESS
    behaviour.tick_once()
    second.on_update.assert_called_once()
    assert behaviour.status == Status.RUNNING

    second.on_update.return_value = Status.SUCCESS
    behaviour.tick_once()
    assert behaviour.status == Status.SUCCESS
    assert first.on_update.call_count == 2


@pytest.mark.parametrize("raw_plan", [
    None,
    "{",
    "null",
    '{"steps": []}',
    json.dumps({"steps": [navigation_step(), {"action": "unsupported", "args": {}}]}),
    json.dumps({"steps": [navigation_step(), navigation_step("unknown")]}),
])
def test_invalid_plan_starts_no_actions(execution, raw_plan):
    behaviour, builder, _ = execution
    if raw_plan is None:
        py_trees.blackboard.Blackboard.unset("gpsr_plan_json")
    else:
        py_trees.blackboard.Blackboard.set("gpsr_plan_json", raw_plan)

    behaviour.tick_once()

    assert behaviour.status == Status.FAILURE
    builder.assert_not_called()
    behaviour.node.get_logger().error.assert_called_once()


def test_child_failure_skips_remaining_steps(execution):
    behaviour, _, children = execution
    set_plan(navigation_step(), navigation_step("gpsr_instruction_point"))
    behaviour.tick_once()
    first, second = children
    first.on_update.return_value = Status.FAILURE

    behaviour.tick_once()

    assert behaviour.status == Status.FAILURE
    second.on_update.assert_not_called()


def test_interruption_and_reinitialisation(execution):
    behaviour, builder, children = execution
    set_plan(navigation_step())
    behaviour.tick_once()
    old_child, = children
    behaviour.stop(Status.INVALID)
    assert old_child.status == Status.INVALID
    old_child.terminate.assert_called_once_with(Status.INVALID)
    old_child.shutdown.assert_called_once()

    set_plan(navigation_step("gpsr_instruction_point"))
    behaviour.tick_once()
    new_child = children[-1]
    builder.assert_called_with(behaviour.node, "gpsr_instruction_point")
    assert new_child is not old_child
    assert behaviour.status == Status.RUNNING
    old_child.on_update.assert_called_once()

    new_child.on_update.return_value = Status.SUCCESS
    behaviour.tick_once()
    assert behaviour.status == Status.SUCCESS

    set_plan()
    behaviour.tick_once()
    assert behaviour.status == Status.FAILURE
    assert new_child.status == Status.INVALID
    new_child.shutdown.assert_called_once()
    assert builder.call_count == 2


@pytest.mark.parametrize("steps", [
    [navigation_step()],
    [
        navigation_step(),
        {"action": "count_objects", "args": {"category": "fruit", "location": "table"}},
        navigation_step("gpsr_instruction_point"),
    ],
])
def test_speech_tree_executes_planner_response(execution, monkeypatch, steps):
    """Drive the real speech tree with simulated speech, service replies and skills."""
    behaviour, _, children = execution
    node = behaviour.node

    def prepare_count(context, category, location):
        def build():
            child = TestSkill()
            children.append(child)
            return child

        return build

    monkeypatch.setitem(SKILL_REGISTRY, "count_objects", Skill(prepare_count, produces_observation=True))
    tts_client = Mock()
    tts_client.service_is_ready.side_effect = [False, True]
    planner_client = Mock()
    planner_reply = Future()
    planner_client.call_async.return_value = planner_reply
    tts_client.call_async.return_value = Future()
    tts_client.call_async.return_value.set_result(SimpleNamespace(success=True))
    node.create_client.side_effect = lambda _, service: {
        "/tts/talk": tts_client,
        "/gpsr/plan": planner_client,
    }[service]
    node.get_clock.return_value.now.side_effect = [
        SimpleNamespace(nanoseconds=1), SimpleNamespace(nanoseconds=2),
    ]
    tree = gpsr.create_behavior_tree(node)
    tree.root.decorated.children[1].duration = 0.0
    tree.setup()
    callback = node.create_subscription.call_args.args[2]

    try:
        tree.tick()
        assert tree.root.status == Status.RUNNING
        tts_client.call_async.assert_not_called()
        tree.tick()
        command = "run the GPSR test command"
        callback(String(data=command))
        tree.tick()
        assert planner_client.call_async.call_args.args[0].command == command
        assert children == []

        planner_reply.set_result(SimpleNamespace(success=True, plan_json=json.dumps({
            "steps": steps,
        })))
        tree.tick()
        assert len(children) == len(steps)
        assert tree.root.status == Status.RUNNING
        for index, child in enumerate(children):
            assert child.status == Status.RUNNING
            assert all(later.status == Status.INVALID for later in children[index + 1:])
            child.on_update.return_value = Status.SUCCESS
            tree.tick()
        assert tree.root.status == Status.SUCCESS
    finally:
        tree.shutdown()
        py_trees.blackboard.Blackboard.unset("speech_last_text")
        py_trees.blackboard.Blackboard.unset("speech_last_stamp_ns")


@pytest.mark.parametrize("heard_command", [True, False])
def test_gpsr_grammar_restores_free(tmp_path, heard_command):
    """Apply the generated phrases and restore free recognition after listening."""
    grammar = tmp_path / "grammar.json"
    phrases = ["go to the living room", "[unk]"]
    grammar.write_text(json.dumps(phrases), encoding="utf-8")
    node = Mock()
    node.get_clock.return_value.now.side_effect = [
        SimpleNamespace(nanoseconds=1), SimpleNamespace(nanoseconds=2),
    ]
    client = node.create_client.return_value
    applied = Future()
    restored = Future()
    client.call_async.side_effect = [applied, restored]
    listener = gpsr._speech_listener(node, str(grammar))
    timeout = listener.children[1].decorated.decorated
    callback = node.create_subscription.call_args.args[2]

    listener.tick_once()
    request = client.call_async.call_args.args[0]
    assert request.mode == "CUSTOM"
    assert list(request.phrases) == phrases
    assert timeout.status == Status.INVALID

    applied.set_result(SimpleNamespace(ok=True, message="CUSTOM"))
    listener.tick_once()
    assert timeout.status == Status.RUNNING
    if heard_command:
        callback(String(data=phrases[0]))
    else:
        timeout.finish_time = 0.0

    listener.tick_once()
    assert client.call_async.call_args.args[0].mode == "FREE"
    assert listener.status == Status.RUNNING
    restored.set_result(SimpleNamespace(ok=True, message="FREE"))
    listener.tick_once()
    assert listener.status == (Status.SUCCESS if heard_command else Status.FAILURE)
