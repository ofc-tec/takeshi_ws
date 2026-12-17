import math
import time

import py_trees
from py_trees.common import OneShotPolicy
from rclpy.qos import qos_profile_sensor_data
from robotino_bts.behaviors.init_blackboard import InitBlackboard
from robotino_bts.behaviors.yolo_detect import YoloDetectBehaviour
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener

from takeshi_tree.behaviors.compute_pregrasp import ComputePregrasp
from takeshi_tree.behaviors.move_gripper import MoveGripper
from takeshi_tree.behaviors.move_head import MoveHead
from takeshi_tree.behaviors.move_to_named_pose import MoveToNamedPose
from takeshi_tree.behaviors.move_to_pose import MoveToPose
from takeshi_tree.behaviors.set_joint_values import SetJointValues


ARM_JOINTS = (
    "arm_lift_joint", "arm_flex_joint", "arm_roll_joint",
    "wrist_flex_joint", "wrist_roll_joint",
)
BASE_JOINTS = ("odom_x", "odom_y", "odom_t")
ARM_CONTROLLER = "/arm_trajectory_controller/follow_joint_trajectory"


def _parameter_value(node, name, default):
    """Allow more than one grasp subtree to use the same node parameters."""
    if node.has_parameter(name):
        return node.get_parameter(name).value
    return node.declare_parameter(name, default).value


def create_grasping_subtree(node, *, target_object=None):
    """Build the existing grasp sequence for a plan target or standalone parameter."""
    if target_object is None:
        target_object = _parameter_value(node, "target_object", "any")
    target = target_object.strip()
    group = _parameter_value(node, "planning_group", "whole_body")
    gripper_backend = _parameter_value(node, "gripper_backend", "controller")
    strategy = _parameter_value(node, "grasp_strategy", "top_down")
    clearance = 0.20
    default_descent = 0.15 if strategy == "frontal" else 0.12
    descent = _parameter_value(node, "grasp_descent", default_descent)
    if not target:
        raise ValueError("target_object must be 'any' or a YOLO class label")
    if group not in ("arm", "whole_body"):
        raise ValueError("planning_group must be 'arm' or 'whole_body'")
    if gripper_backend not in ("controller", "moveit"):
        raise ValueError("gripper_backend must be 'controller' or 'moveit'")
    if strategy not in ("top_down", "frontal"):
        raise ValueError("grasp_strategy must be 'top_down' or 'frontal'")
    if not 0.0 < descent <= clearance:
        raise ValueError("grasp_descent must be positive and at most 0.20 m")

    tf_buffer = Buffer(node=node)
    seq = py_trees.composites.Sequence(
        name="Grasping",
        memory=True,
    )
    seq.pregrasp_tf_listener = TransformListener(tf_buffer, node)

    move_head = MoveHead(
        name="MoveHead",
        node=node,
        target=[0.0, -0.2],
    )

    if gripper_backend == "moveit":
        open_gripper = MoveToNamedPose("OpenGripper", node, group="gripper", target="open")
    else:
        open_gripper = MoveGripper("OpenGripper", node, open_hand=True)

    latest_arm = None
    pregrasp_arm = None
    latest_base = None
    detection_joints = None

    def read_joint_sample(sample, joint_names):
        if sample is None or time.monotonic() - sample[0] > 2.0:
            raise ValueError(f"No recent joint state for {', '.join(joint_names)}")
        return sample[1].copy()

    def record_arm(message):
        nonlocal latest_arm
        positions = dict(zip(message.name, message.position))
        if all(joint in positions and math.isfinite(positions[joint]) for joint in ARM_JOINTS):
            latest_arm = (time.monotonic(), [positions[joint] for joint in ARM_JOINTS])

    def record_base(message):
        nonlocal latest_base
        positions = dict(zip(message.name, message.position))
        if all(joint in positions and math.isfinite(positions[joint]) for joint in BASE_JOINTS):
            latest_base = (time.monotonic(), [positions[joint] for joint in BASE_JOINTS])

    node.create_subscription(JointState, "/joint_states", record_arm, qos_profile_sensor_data)
    node.create_subscription(JointState, "/odom_joint_states", record_base, qos_profile_sensor_data)

    class SaveDetectionJoints(py_trees.behaviour.Behaviour):
        def update(self):
            nonlocal detection_joints
            try:
                arm = read_joint_sample(latest_arm, ARM_JOINTS)
                base = read_joint_sample(latest_base, BASE_JOINTS)
            except ValueError as error:
                node.get_logger().error(f"Cannot save the initial YOLO joint state: {error}")
                return py_trees.common.Status.FAILURE

            detection_joints = dict(zip(ARM_JOINTS + BASE_JOINTS, arm + base))
            return py_trees.common.Status.SUCCESS

    def restore_detection_joints():
        if detection_joints is None:
            raise ValueError("No saved initial YOLO joint state")
        return detection_joints

    def lower_arm():
        nonlocal pregrasp_arm
        pregrasp_arm = None
        positions = read_joint_sample(latest_arm, ARM_JOINTS)
        pregrasp_arm = positions.copy()
        available_travel = max(0.0, positions[0])
        actual_descent = min(descent, available_travel)
        positions[0] = available_travel - actual_descent
        if actual_descent < descent:
            node.get_logger().warn(
                f"Arm lift limit caps grasp descent at {actual_descent:.3f} m "
                f"of the requested {descent:.3f} m"
            )
        return positions

    def restore_arm():
        if pregrasp_arm is None:
            raise ValueError("No saved pregrasp arm positions")
        return pregrasp_arm

    seq.add_children([
        move_head,
        InitBlackboard(target_object=target),
        SaveDetectionJoints("SaveDetectionJoints"),
        py_trees.decorators.Timeout(
            name="DetectTargetWithTimeout",
            child=YoloDetectBehaviour("DetectTarget", node),
            duration=15.0,
        ),
        ComputePregrasp(node, tf_buffer, clearance, strategy=strategy),
        MoveToPose(
            "MoveToPregrasp",
            node,
            group_name=group,
            blackboard_key="pregrasp_pose",
            orientation_tolerance=0.10,
            velocity_scaling=0.95,
            acceleration_scaling=0.95,
            timeout_sec=300.0,
        ),
        open_gripper,
    ])

    if gripper_backend == "moveit":
        close_gripper = MoveToNamedPose("CloseGripper", node, group="gripper", target="close")
    else:
        close_gripper = MoveGripper("CloseGripper", node, open_hand=False)
    seq.add_children([
        SetJointValues("LowerToGrasp", ARM_CONTROLLER, ARM_JOINTS, lower_arm),
        close_gripper,
        SetJointValues("ReturnToPregrasp", ARM_CONTROLLER, ARM_JOINTS, restore_arm),
        MoveToNamedPose(
            "ReturnToDetectionJoints",
            node,
            group="whole_body_weighted",
            target="initial YOLO joint state",
            timeout_sec=300.0,
            joint_target=restore_detection_joints,
        ),
        MoveHead(name="RestoreDetectionHeadPose", node=node, target=[0.0, -0.2]),
        py_trees.decorators.Timeout(
            name="DetectAfterReturnWithTimeout",
            child=YoloDetectBehaviour("DetectAfterReturn", node),
            duration=15.0,
        ),
    ])

    return seq


def create_behavior_tree(node):
    root = py_trees.decorators.OneShot(
        name="ROOT",
        child=create_grasping_subtree(node),
        policy=OneShotPolicy.ON_COMPLETION,
    )

    return py_trees.trees.BehaviourTree(root)
