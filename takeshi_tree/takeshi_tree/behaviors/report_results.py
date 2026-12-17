"""Speak a completed GPSR observation using the shared TTS behavior."""

import py_trees
from robotino_bts.behaviors.talk_behaviors import SayTextBehaviour


class ReportResults(SayTextBehaviour):
    """Report the latest observation result produced by the plan."""

    def __init__(self, node):
        super().__init__(name="ReportResults", node=node, text="", wait=True)
        self.bb = self.attach_blackboard_client()
        self.bb.register_key(key="count", access=py_trees.common.Access.READ)
        self.bb.register_key(key="count_label", access=py_trees.common.Access.READ)
        self.bb.register_key(key="detection_result", access=py_trees.common.Access.READ)
        self._has_result = False

    def initialise(self):
        count = self.bb.count if self.bb.exists("count") else None
        label = self.bb.count_label if self.bb.exists("count_label") else None
        if type(count) is int and count >= 0 and isinstance(label, str) and label:
            self.text = f"I detected {count} {label}."
        elif self.bb.exists("detection_result"):
            object_name, location, found = self.bb.detection_result
            outcome = "I saw" if found else "I did not see"
            if object_name == "person" and location != "table":
                self.text = f"{outcome} a person in the {location}."
            else:
                self.text = f"{outcome} the {object_name} at the {location}."
        else:
            self._has_result = False
            self.node.get_logger().error("No observation result to report")
            return
        self._has_result = True
        super().initialise()

    def update(self):
        if not self._has_result:
            return py_trees.common.Status.FAILURE
        return super().update()
