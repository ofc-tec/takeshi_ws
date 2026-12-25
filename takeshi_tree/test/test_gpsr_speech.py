"""Exercise the receptionist dialogue sequence without audio hardware."""

import json
from pathlib import Path
from unittest.mock import Mock

import py_trees
from py_trees.common import Status
import pytest
from std_msgs.msg import String

from takeshi_tree.plan_to_bt import build_gpsr_tree, prepare_gpsr_plan
from takeshi_tree.skill_registry import skill_arguments


def test_dialogue():
    """Check prompt playback, freshness, and reply rendering."""
    node = Mock()
    clock = node.get_clock().now.return_value
    client = node.create_client.return_value
    client.call_async.return_value.result.return_value.success = True
    plan = json.loads((Path(__file__).parents[1] / 'examples/gpsr_dialogue.json').read_text())
    root = build_gpsr_tree(plan, node)
    callback = node.create_subscription.call_args.args[2]
    assert node.create_subscription.call_args.args[1] == '/speech/text'
    root.tick_once()
    req = client.call_async.call_args.args[0]
    assert req.wait and req.text == 'What is your name?'
    clock.nanoseconds = 1
    callback(String(data='old'))
    cooldown = root.children[0].children[1]
    assert cooldown.duration == 1.8
    cooldown.finish_time = 0
    clock.nanoseconds = 2
    root.tick_once()
    assert root.status == Status.RUNNING
    clock.nanoseconds = 3
    callback(String(data='  '))
    root.tick_once()
    assert client.call_async.call_count == 1
    callback(String(data='Ana'))
    root.tick_once()
    assert root.status == Status.SUCCESS
    assert client.call_async.call_args.args[0].text == 'I heard Ana.'
    py_trees.trees.BehaviourTree(root).shutdown()
    node.destroy_subscription.assert_called_once()
    for key in ('speech_last_text', 'speech_last_stamp_ns'):
        py_trees.blackboard.Blackboard.unset(key)


def test_plan_capabilities():
    """Validate the planner contract without creating ROS resources."""
    assert skill_arguments()['say'] == ['text']
    assert skill_arguments()['listen'] == ['prompt']
    node = Mock()
    prepare_gpsr_plan({'steps': [
        {'action': 'listen', 'args': {}},
        {'action': 'say', 'args': {'text': '{speech_last_text}'}},
    ]}, node)
    node.create_subscription.assert_not_called()
    node.create_client.assert_not_called()


@pytest.mark.parametrize('text', ['', None, '{count}', '{speech_last_text}', '{x.y}', '{'])
def test_invalid_or_stale_speech(text):
    """Reject malformed templates and values from earlier plans."""
    with pytest.raises(ValueError):
        prepare_gpsr_plan({'steps': [{'action': 'say', 'args': {'text': text}}]}, Mock())


def test_ask_then_answer():
    from concurrent.futures import Future
    from robotino_interfaces.srv import PlanGpsr
    from takeshi_tree.gpsr_dialogue import answer_request

    node = Mock()
    node.known_locations = {'kitchen': {'x': 1, 'y': 2}}
    plan = json.loads((Path(__file__).parents[1] / 'examples/gpsr_answer.json').read_text())
    prepare_gpsr_plan(plan, node)
    with pytest.raises(ValueError, match='earlier ask or listen'):
        prepare_gpsr_plan({'steps': plan['steps'][-1:]}, node)
    clock = node.get_clock().now.return_value
    tts, qa = Mock(), Mock()
    node.create_client.side_effect = lambda srv, name, **kw: qa if name == '/gpsr/answer' else tts
    tts.call_async.return_value.result.return_value.success = True
    future = Future()
    qa.call_async.return_value = future
    root = build_gpsr_tree({'steps': plan['steps'][2:]}, node)
    callback = node.create_subscription.call_args.args[2]
    root.tick_once()
    assert tts.call_async.call_args.args[0].text == 'What is your question?'
    clock.nanoseconds = 1
    callback(String(data='stale'))
    root.children[0].children[1].finish_time = 0
    clock.nanoseconds = 2
    root.tick_once()
    qa.call_async.assert_not_called()
    clock.nanoseconds = 3
    callback(String(data='What is two plus two?'))
    root.tick_once()
    assert root.status == Status.RUNNING
    request = qa.call_async.call_args.args[0]
    assert request.command == 'What is two plus two?'
    model = Mock()
    model.invoke.return_value.text = 'Four.'
    future.set_result(answer_request(model, request, PlanGpsr.Response(), Mock()))
    root.tick_once()
    assert root.status == Status.SUCCESS
    assert tts.call_async.call_args.args[0].text == 'Four.'
    py_trees.trees.BehaviourTree(root).shutdown()
    for key in ('speech_last_text', 'speech_last_stamp_ns', 'gpsr_answer'):
        py_trees.blackboard.Blackboard.unset(key)
