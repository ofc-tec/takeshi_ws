# Takeshi visual question answering

The vision launch starts one server. It loads cached HuggingFaceTB/SmolVLM-500M-Instruct
weights once, using CUDA when available and CPU otherwise. Python needs torch,
transformers (tested with 4.49.0), Pillow and ROS cv_bridge. The optional person
check loads Ultralytics YOLO once on first use. Its pose_weights parameter defaults
to ~/takeshi_ws/yolo11n-pose.pt.

Build from the workspace root and source the overlay in every new terminal.

```bash
PYTHONNOUSERSITE=1 colcon build --symlink-install --packages-select takeshi_vlm
source install/setup.bash
ros2 run takeshi_vlm ask_image
```

Skip the last command if vision_takeshi.launch.py is already running the server.
In another sourced terminal, query the next frame on /head_rgbd_sensor/rgb/image_raw.

```bash
ros2 service call /vlm/ask_image takeshi_vlm/srv/AskImage "{question: 'Are there snacks on the table?'}"
```

For a specific frame or crop, pass a sensor_msgs/Image directly.

```python
from takeshi_vlm.srv import AskImage

client = node.create_client(AskImage, '/vlm/ask_image')
request = AskImage.Request(image=frame, question='What is on the table?')
future = client.call_async(request)
```

Check response.success before using response.answer. Failures set response.error.
An empty image triggers a fresh capture on the image_topic parameter with a
10-second timeout. Set require_single_person for one person with visible shoulders.
The server returns a successful "unknown" if that check fails. Requests run
serially. Cancelling a client future does not interrupt inference on the server.
