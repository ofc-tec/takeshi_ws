"""GPSR dialogue using Robotino receptionist speech behaviors."""

import json
from time import monotonic
from string import Formatter

import py_trees
from robotino_interfaces.srv import PlanGpsr
from robotino_bts.behaviors.wait_for_text import WaitForText

from takeshi_tree.behaviors.speech import SayWithDiscovery


def validate_text(text, available):
    """Only allow simple fields produced by earlier steps in this plan."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('speech requires non-empty text')
    for _, field, spec, conversion in Formatter().parse(text):
        if field is not None and (field not in available or spec or conversion):
            raise ValueError(f'unavailable or invalid speech field {field!r}')


class Say(SayWithDiscovery):
    """Speak a validated template using current blackboard values."""

    def __init__(self, node, text):
        super().__init__(name='Say', node=node, text=self.render, wait=True, completion_sec=30.0)
        self.template = text
        self.bb = self.attach_blackboard_client()
        self.fields = {f for _, f, _, _ in Formatter().parse(text) if f is not None}
        for field in self.fields:
            self.bb.register_key(key=field, access=py_trees.common.Access.READ)

    def render(self):
        """Resolve fields when playback begins."""
        values = {key: self.bb.get(key) for key in self.fields}
        if any(value is None for value in values.values()):
            raise ValueError('Missing speech value')
        return self.template.format_map(values)

    def update(self):
        """Fail if the speech service skipped an unresolved message."""
        status = super().update()
        if self._speaking and self._skip_speaking:
            return py_trees.common.Status.FAILURE
        return status

    def shutdown(self):
        """Release the ROS resource owned by this plan."""
        if self._client is not None:
            self.node.destroy_client(self._client)
            self._client = None


class ListenText(WaitForText):
    """Ignore empty recognition messages."""

    def _cb(self, msg):
        if msg.data.strip():
            super()._cb(msg)

    def shutdown(self):
        """Release the ROS resource owned by this plan."""
        if self._sub is not None:
            self.node.destroy_subscription(self._sub)
            self._sub = None


def create_listen(node, prompt, after_say):
    """Wait for fresh speech after any prompt has finished."""
    children = []
    if prompt is not None:
        children.append(Say(node, prompt))
    if prompt is not None or after_say:
        # Match Robotino's meet_guest cooldown before opening the freshness gate.
        children.append(py_trees.timers.Timer(name='AfterAskCooldown', duration=1.8))
    children.append(py_trees.decorators.Timeout(
        name='ListenWithTimeout', child=ListenText(name='ListenText', node=node),
        duration=15.0,
    ))
    return py_trees.composites.Sequence(name='Listen', memory=True, children=children)


class GenerateAnswer(py_trees.behaviour.Behaviour):
    """Request plain speech, never an executable plan."""

    def __init__(self, node):
        super().__init__('GenerateAnswer')
        self.node = node
        self.client = node.create_client(PlanGpsr, '/gpsr/answer')
        self.future = None
        self.bb = self.attach_blackboard_client()
        self.bb.register_key('speech_last_text', py_trees.common.Access.READ)
        self.bb.register_key('gpsr_answer', py_trees.common.Access.WRITE)

    def initialise(self):
        self.bb.unset('gpsr_answer')
        self.deadline = monotonic() + 45.0

    def update(self):
        status = py_trees.common.Status
        try:
            if monotonic() >= self.deadline:
                raise TimeoutError('/gpsr/answer timed out')
            if self.future is None:
                if not self.client.service_is_ready():
                    return status.RUNNING
                question = self.bb.speech_last_text.strip()
                if not question:
                    raise ValueError('Empty question')
                self.future = self.client.call_async(PlanGpsr.Request(command=question))
            if not self.future.done():
                return status.RUNNING
            response = self.future.result()
            if not response.success:
                raise ValueError(response.error)
            answer = json.loads(response.plan_json)['answer']
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError('Invalid answer')
            self.bb.gpsr_answer = answer.strip()
            return status.SUCCESS
        except Exception as exc:
            self.node.get_logger().error(f'GPSR answer failed: {exc}')
            return status.FAILURE

    def terminate(self, new_status):
        if self.future is not None and not self.future.done():
            self.future.cancel()
        self.future = None

    def shutdown(self):
        if self.client is not None:
            self.node.destroy_client(self.client)
            self.client = None


def create_answer(node):
    return py_trees.composites.Sequence(
        name='Answer', memory=True,
        children=[GenerateAnswer(node), Say(node, '{gpsr_answer}')],
    )
