"""Query the shared VLM for one visible person's shirt colour."""

from time import monotonic

import py_trees
from py_trees.common import Access, Status
from takeshi_vlm.srv import AskImage

from takeshi_tree.shirt_color import QUESTION, normalize_color


class GetShirtColor(py_trees.behaviour.Behaviour):
    def __init__(self, node):
        super().__init__('GetShirtColor')
        self.node = node
        self.bb = self.attach_blackboard_client()
        for key in ('shirt_color', 'shirt_report'):
            self.bb.register_key(key, Access.WRITE)
        self.client = node.create_client(AskImage, '/vlm/ask_image')
        self.future = None

    def initialise(self):
        self.bb.unset('shirt_color')
        self.bb.unset('shirt_report')
        self.deadline = monotonic() + 120

    def update(self):
        try:
            if monotonic() >= self.deadline:
                raise TimeoutError('/vlm/ask_image timed out')
            if self.future is None:
                if not self.client.service_is_ready():
                    return Status.RUNNING
                request = AskImage.Request(question=QUESTION, require_single_person=True)
                self.future = self.client.call_async(request)
            if not self.future.done():
                return Status.RUNNING
            result = self.future.result()
            if not result.success:
                raise RuntimeError(result.error)
            color = normalize_color(result.answer)
            self.bb.shirt_color = color
            self.bb.shirt_report = (
                'I could not tell the shirt color.' if color == 'unknown'
                else f'The shirt is {color}.'
            )
            self.node.get_logger().info(self.bb.shirt_report)
            return Status.SUCCESS
        except Exception as error:
            self.node.get_logger().error(f'GetShirtColor failed: {error}')
            return Status.FAILURE

    def terminate(self, new_status):
        if self.future is not None and not self.future.done():
            self.future.cancel()
        self.future = None

    def shutdown(self):
        self.terminate(Status.INVALID)
        if self.client is not None:
            self.node.destroy_client(self.client)
            self.client = None
