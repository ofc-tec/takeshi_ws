"""Request a validated GPSR plan for the recognized speech."""

from time import monotonic

import py_trees
from robotino_interfaces.srv import PlanGpsr


class RequestGpsrPlan(py_trees.behaviour.Behaviour):
    """Store a successful service response on the speech tree blackboard."""

    def __init__(self, node, timeout=120.0):
        super().__init__("RequestGpsrPlan")
        self.node = node
        self.timeout = timeout
        self.client = node.create_client(PlanGpsr, "/gpsr/plan")
        self.bb = self.attach_blackboard_client()
        self.bb.register_key(key="speech_last_text", access=py_trees.common.Access.READ)
        self.bb.register_key(key="gpsr_plan_json", access=py_trees.common.Access.WRITE)

    def initialise(self):
        self.bb.unset("gpsr_plan_json")
        self.deadline = monotonic() + self.timeout
        self.future = None

    def update(self):
        status = py_trees.common.Status
        if monotonic() >= self.deadline:
            self.node.get_logger().error("Timed out waiting for /gpsr/plan")
            return status.FAILURE
        try:
            if self.future is None:
                if not self.client.service_is_ready():
                    return status.RUNNING
                self.future = self.client.call_async(
                    PlanGpsr.Request(command=self.bb.speech_last_text),
                )
            if not self.future.done():
                return status.RUNNING
            response = self.future.result()
        except Exception as exc:
            self.node.get_logger().error(f"GPSR plan request failed: {exc}")
            return status.FAILURE
        if not response.success or not response.plan_json:
            self.node.get_logger().error(f"GPSR planner rejected the request: {response.error}")
            return status.FAILURE
        self.bb.gpsr_plan_json = response.plan_json
        self.node.get_logger().info(f"GPSR plan: {response.plan_json}")
        return status.SUCCESS

    def terminate(self, new_status):
        if self.future is not None and not self.future.done():
            self.future.cancel()
