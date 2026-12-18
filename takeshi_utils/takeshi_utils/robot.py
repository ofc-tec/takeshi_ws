"""Node-owned resources. The caller owns ROS initialization and spinning."""

from functools import cached_property

from .nav_utils import Base
from .tf_utils import Frames


class Takeshi:
    """Create resources on first use, independently of the task framework."""

    def __init__(self, node):
        self.node = node
        self._services = {}

    def service_client(self, service_type, name):
        """Reuse a client for the same service type and name on this node."""
        key = (service_type, name)
        if key not in self._services:
            self._services[key] = self.node.create_client(service_type, name)
        return self._services[key]

    @cached_property
    def tf(self):
        return Frames(self.node)

    @cached_property
    def base(self):
        return Base(self.node, self.tf)


def get_robot(node):
    """Return the interface shared by all tasks built on this node."""
    if '_takeshi_robot' not in vars(node):
        node._takeshi_robot = Takeshi(node)
    return node._takeshi_robot
