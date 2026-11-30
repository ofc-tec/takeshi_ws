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
ARM_CONTROLLER = "/arm_trajectory_controller/follow_joint_trajectory"


def create_grasping_subtree(node):
    target = node.declare_parameter("target_object", "any").value.strip()
    group = node.declare_parameter("planning_group", "whole_body").value
    gripper_backend = node.declare_parameter("gripper_backend", "controller").value
    clearance = 0.20
    descent = node.declare_parameter("grasp_descent", 0.10).value
    if not target:
        raise ValueError("target_object must be 'any' or a YOLO class label")
    if group not in ("arm", "whole_body"):
        raise ValueError("planning_group must be 'arm' or 'whole_body'")
    if gripper_backend not in ("controller", "moveit"):
        raise ValueError("gripper_backend must be 'controller' or 'moveit'")
    if not 0.0 < descent <= clearance:
        raise ValueError("grasp_descent must be positive and at most 0.20 m")

    tf_buffer = Buffer(node=node)
    node.pregrasp_tf_listener = TransformListener(tf_buffer, node)

    seq = py_trees.composites.Sequence(
        name="Grasping",
        memory=True,
    )

    move_head = MoveHead(
        name="MoveHead",
        node=node,
        target=[0.0, -0.2],
    )

    if gripper_backend == "moveit":
        open_gripper = MoveToNamedPose("OpenGripper", node, group="gripper", target="open")
        close_gripper = MoveToNamedPose("CloseGripper", node, group="gripper", target="close")
    else:
        open_gripper = MoveGripper("OpenGripper", node, open_hand=True)
        close_gripper = MoveGripper("CloseGripper", node, open_hand=False)

    latest_arm = None
    pregrasp_arm = None

    def record_arm(message):
        nonlocal latest_arm
        positions = dict(zip(message.name, message.position))
        if all(joint in positions and math.isfinite(positions[joint]) for joint in ARM_JOINTS):
            latest_arm = (time.monotonic(), [positions[joint] for joint in ARM_JOINTS])

    node.create_subscription(JointState, "/joint_states", record_arm, qos_profile_sensor_data)

    def lower_arm():
        nonlocal pregrasp_arm
        pregrasp_arm = None
        sample = latest_arm
        if sample is None or time.monotonic() - sample[0] > 2.0:
            raise ValueError("No recent arm joint state")
        positions = sample[1].copy()
        positions[0] -= descent
        if positions[0] < 0.0:
            raise ValueError("Grasp descent would exceed the lower arm lift limit")
        pregrasp_arm = sample[1]
        return positions

    def restore_arm():
        if pregrasp_arm is None:
            raise ValueError("No saved pregrasp arm positions")
        return pregrasp_arm

    seq.add_children([
        move_head,
        InitBlackboard(target_object=target),
        py_trees.decorators.Timeout(
            name="DetectTargetWithTimeout",
            child=YoloDetectBehaviour("DetectTarget", node),
            duration=15.0,
        ),
        ComputePregrasp(node, tf_buffer, clearance),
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
        SetJointValues("LowerToGrasp", ARM_CONTROLLER, ARM_JOINTS, lower_arm),
        close_gripper,
        SetJointValues("ReturnToPregrasp", ARM_CONTROLLER, ARM_JOINTS, restore_arm),
    ])

    return seq


def create_behavior_tree(node):
    root = py_trees.decorators.OneShot(
        name="ROOT",
        child=create_grasping_subtree(node),
        policy=OneShotPolicy.ON_COMPLETION,
    )

    return py_trees.trees.BehaviourTree(root)
