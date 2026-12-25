#!/usr/bin/python3
"""Serve one request at a time with resident vision weights."""

from pathlib import Path

from cv_bridge import CvBridge
from PIL import Image
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.wait_for_message import wait_for_message
from sensor_msgs.msg import Image as CameraImage
from takeshi_vlm.srv import AskImage


class VisionModel:
    def __init__(self, name):
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.device == 'cpu':
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.processor = AutoProcessor.from_pretrained(name, local_files_only=True)
        self.processor.image_processor.do_image_splitting = False
        self.processor.image_processor.size = {'longest_edge': 512}
        self.model = AutoModelForVision2Seq.from_pretrained(
            name, local_files_only=True, use_safetensors=True, attn_implementation='eager',
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
        ).to(self.device).eval()

    def ask(self, image, question):
        import torch

        messages = [{'role': 'user', 'content': [
            {'type': 'image'}, {'type': 'text', 'text': question},
        ]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[image], return_tensors='pt').to(self.device)
        inputs['pixel_values'] = inputs['pixel_values'].to(self.model.dtype)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=100, do_sample=False)
        tokens = output[:, inputs['input_ids'].shape[1]:]
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()


class ImageServer(Node):
    def __init__(self):
        super().__init__('vlm_server')
        self.topic = self.declare_parameter('image_topic', '/head_rgbd_sensor/rgb/image_raw').value
        self.weights = self.declare_parameter(
            'pose_weights', str(Path.home() / 'takeshi_ws/yolo11n-pose.pt'),
        ).value
        name = self.declare_parameter('model', 'HuggingFaceTB/SmolVLM-500M-Instruct').value
        self.bridge = CvBridge()
        self.pose = None
        self.vlm = VisionModel(name)
        self.create_service(AskImage, '/vlm/ask_image', self.answer)
        self.get_logger().info(f'/vlm/ask_image ready on {self.vlm.device} with {name}')

    def single_person(self, image):
        if self.pose is None:
            from ultralytics import YOLO
            if not Path(self.weights).is_file():
                raise FileNotFoundError(self.weights)
            self.pose = YOLO(self.weights)
        result = self.pose.predict(image, conf=0.4, verbose=False)[0]
        return (len(result.boxes) == 1 and result.keypoints is not None
                and all(score >= 0.4 for score in result.keypoints.conf[0, 5:7].tolist()))

    def answer(self, request, response):
        try:
            question = request.question.strip()
            if not question:
                raise ValueError('A question is required')
            frame = request.image
            if not frame.data:
                ok, frame = wait_for_message(
                    CameraImage, self, self.topic, qos_profile=qos_profile_sensor_data,
                    time_to_wait=10.0,
                )
                if not ok:
                    raise TimeoutError(f'No fresh image on {self.topic}')
            image = Image.fromarray(self.bridge.imgmsg_to_cv2(frame, desired_encoding='rgb8'))
            if request.require_single_person and not self.single_person(image):
                response.answer = 'unknown'
            else:
                response.answer = self.vlm.ask(image, question)
            if not response.answer:
                raise ValueError('Empty model answer')
            response.success = True
        except Exception as exc:
            response.error = str(exc)
            self.get_logger().error(f'Image query failed: {exc}')
        return response


def main():
    rclpy.init()
    node = None
    try:
        node = ImageServer()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
