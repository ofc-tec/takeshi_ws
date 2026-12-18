# Takeshi robot interface

Use `get_robot(node)` in each behavior or script. The first call attaches an
interface to the supplied ROS 2 node. Later calls on that node share TF,
navigation, and service clients. The caller initializes ROS, spins the node,
and destroys it. Importing this package starts no ROS resources.

Build from the workspace root after sourcing ROS and the Robotino overlay.

```bash
colcon build --symlink-install --packages-select takeshi_utils takeshi_tree
source install/setup.bash
```

## Inspect a target

```python
from takeshi_utils import get_robot

robot = get_robot(node)
frames = robot.tf
# Spin the node to receive transforms before looking them up.
target = frames.get_tf('human', 'map')
distance = frames.distance_to('human')
bearing = frames.angle_to('human')
```

Lookups are immediate and raise `tf2_ros.TransformException` if unavailable.
Distance and bearing use the XY plane of `base_link` by default, in meters and
radians. Supply `when=` as a ROS Time to get_tf or transform_point for an
image-time lookup. The human frame is published once per acquisition. Start
the listener before detection and use the same clock as the detector.

## Send a navigation goal

The following example commands motion. Use it in a standalone script with
a spinning ROS system and a freshly acquired target.

```python
import time
import rclpy

operation = robot.base.move_d_to('human', 1.5)
deadline = time.monotonic() + 60
try:
    while not operation.done():
        if time.monotonic() >= deadline:
            raise TimeoutError('Approach timed out')
        rclpy.spin_once(node, timeout_sec=0.05)
    print(operation.succeeded())
finally:
    operation.cancel()  # No effect after completion.
```

In an executor, poll `done()` once per tick and let the executor spin. Cancellation
is asynchronous, including when acceptance is still pending. Keep spinning to
allow cancellation to reach the server. A cancellation request does not
confirm that the base has stopped.

- `move_base(x, y, yaw, frame='map')` uses Toyota's `/move_base/move` action.
- `move_d_to(target, distance)` faces the target and keeps the current XY if
  already inside the standoff. The goal is a snapshot and does not track motion.
- `line_up_tf(target)` projects the robot onto an oriented target's X axis
  and matches its yaw. Use a frame with meaningful orientation, such as a
  shelf. The human frame has identity rotation and carries no facing direction.

The TF-based goals reject dynamic targets older than five seconds by default.
Zero-stamped static frames are exempt. Both operations use planned navigation.
Final accuracy depends on the navigation controller and its goal tolerances.
