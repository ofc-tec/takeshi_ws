"""GPSR dialogue using Robotino receptionist speech behaviors."""

from string import Formatter

import py_trees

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
