"""Shared DDS discovery for GPSR prompts and optional announcements."""

from time import monotonic

from py_trees.common import Status
from robotino_bts.behaviors.talk_behaviors import SayTextBehaviour


class DiscoveryWindow:
    """Allow a sequence of optional announcements one shared DDS startup wait."""

    def __init__(self):
        self.deadline = None

    def start(self):
        if self.deadline is None:
            self.deadline = monotonic() + 10.0


class SayWithDiscovery(SayTextBehaviour):
    """Wait for discovery before delegating text resolution and speech to Robotino."""

    def __init__(self, *args, completion_sec=None, discovery=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.completion_sec = completion_sec
        self.discovery = discovery

    def initialise(self):
        if self._client is None:
            self.setup()
        self._window = self.discovery or DiscoveryWindow()
        self._window.start()
        self._completion_deadline = None
        self._speaking = False

    def update(self):
        if not self._speaking:
            if not self._client.service_is_ready():
                if monotonic() < self._window.deadline:
                    return Status.RUNNING
                self.node.get_logger().warning(
                    f'{self.name}: {self.service_name} unavailable after discovery window',
                )
                return Status.FAILURE
            # SayTextBehaviour resolves callables, checks wait_for_service and
            # sends one request. Subsequent ticks only poll its future.
            super().initialise()
            self._speaking = True
            if self.completion_sec is not None:
                self._completion_deadline = monotonic() + self.completion_sec

        status = super().update()
        if (status == Status.RUNNING and self._completion_deadline is not None
                and monotonic() >= self._completion_deadline):
            self.node.get_logger().warning(
                f'{self.name} timed out waiting for {self.service_name} to finish',
            )
            self._future.cancel()
            return Status.FAILURE
        return status
