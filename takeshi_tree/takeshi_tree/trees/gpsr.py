"""Build the GPSR speech, planning and execution tree."""

import py_trees
from robotino_bts.behaviors.talk_behaviors import SayTextBehaviour
from robotino_bts.behaviors.wait_for_text import WaitForText


class InstructionTimeout(py_trees.decorators.Timeout):
    """Log when the listener times out without hearing a command."""

    def __init__(self, node):
        super().__init__(
            name="ListenWithTimeout",
            child=WaitForText(name="GetInstruction", node=node),
            duration=15.0,
        )
        self.node = node

    def update(self):
        status = super().update()
        if status == py_trees.common.Status.FAILURE:
            self.node.get_logger().warning("No instruction heard within 15 seconds")
        return status


def create_behavior_tree(node):
    """Capture and execute one spoken command."""
    from takeshi_tree.behaviors.execute_gpsr_plan import ExecuteGpsrPlan
    from takeshi_tree.behaviors.request_gpsr_plan import RequestGpsrPlan

    sequence = py_trees.composites.Sequence(
        name="GPSR",
        memory=True,
        children=[
            SayTextBehaviour(
                name="Say",
                node=node,
                text="Give me instructions.",
                wait=True,
            ),
            py_trees.timers.Timer(name="AfterPromptCooldown", duration=1.8),
            InstructionTimeout(node),
            RequestGpsrPlan(node),
            ExecuteGpsrPlan(node),
        ],
    )
    root = py_trees.decorators.OneShot(
        name="ROOT",
        child=sequence,
        policy=py_trees.common.OneShotPolicy.ON_COMPLETION,
    )
    return py_trees.trees.BehaviourTree(root)
