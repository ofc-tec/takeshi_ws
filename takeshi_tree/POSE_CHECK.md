# Standalone pose check

With the Robotino and Takeshi overlays sourced and /pose_detect receiving RGB,
run once per frame of interest.

```bash
ros2 run takeshi_tree pose_check --ros-args -p debug_path:=/tmp/poses.png
```

Omit debug_path for log output only. With a path, the server also publishes
the YOLO overlay on /vision/pose_debug_image. The PNG shows one independently
scaled skeleton per detection in service order. Orange limb joints are the
person's left, blue their right. Indices are local to one response.

Use classify(response) from takeshi_tree.pose_classifier with want_3d=False.
The classifier assumes an upright camera. Missing or ambiguous posture is
None. A horizontal torso indicates lying. Bent hips or knees or a short
projected thigh suggest sitting. Standing requires straight hips and knees.
Crouching, foreshortening, occlusion and camera tilt can confuse these rules.

Arm names use anatomical sides. Pointing uses image direction, following
the elbow-to-wrist vector in ROS 1 utils_pointing.py. A straight near-horizontal
point takes priority over a slight wrist rise on that arm. Arms resting toward
the hip are ignored. The static waving shortcut follows the intent of ROS 1
sos_service_waving.py. Either wrist above its shoulder by the configured margin
counts as raising that arm and waving. An elbow alone is insufficient.

Override floats with ROS arguments such as `-p pointing_deg:=20.0`.
Defaults are min_confidence 0.3, lying_deg 30.0, sitting_deg 125.0,
standing_deg 150.0, thigh_ratio 0.35 (thigh/shin), raised_ratio 0.12
(height/upper arm length, using shoulder-to-wrist length if elbow is absent),
resting_deg 30.0, straight_deg 150.0 and pointing_deg 25.0.

Run `python3 -m pytest -q test/test_pose_classifier.py` from this package.

## How GPSR uses the classifier

Read examples/gpsr_pose.json alongside test/test_pose_skill.py. Change waving
to standing, sitting, lying, raising_left_arm, raising_right_arm, pointing_left
or pointing_right to select another group in the current camera view.

1. The JSON action selects SKILL_REGISTRY['classify_pose'] in skill_registry.py.
   The signature of _prepare_pose(context, label) exposes label as the single
   plan argument. The registry supplies context. Try 'dancing' to see validation
   reject the plan before a ROS client is created.
2. partial(ClassifyPose, context.node, label) saves the constructor and arguments.
   The plan factory calls it only after every step validates. This lets a later
   say step check that count and count_label will be available.
3. The first tick starts a 30-second deadline. Once the service is ready, update
   sends one request. RUNNING lets ROS process the reply between ticks. The saved
   future prevents repeated calls. A timeout or invalid response returns FAILURE.
4. On SUCCESS, pose_results holds all people from this pose check. The count
   sums one Boolean per person, so two raised arms still count as one waving
   person. A valid empty response gives zero. The say step reads count and
   count_label from the blackboard when it runs.
5. This is a stationary observation. It does not establish a 3D target for
   approach_person. GPSR uses the classifier defaults. The pose_check node's
   ROS parameters belong to that standalone process.

From the sourced workspace root, run the example with a simulated service reply
and inspect the assertions without moving the robot or starting speech.

```bash
cd src/takeshi_tree
python3 -m pytest -v test/test_pose_skill.py
```
