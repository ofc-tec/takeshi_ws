#!/usr/bin/env python3
# robotino_bts/task_manager.py

import os
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter

import yaml

import py_trees
import py_trees_ros

from takeshi_tree.trees import gpsr, grasping_tree, test_navigation


TREE_FACTORIES = {
    "test_navigation": test_navigation.create_behavior_tree,
    "grasping_tree": grasping_tree.create_behavior_tree,
    "gpsr": gpsr.create_behavior_tree,
}


class BTExecutor(Node):
    """
    Owns known_locations and builds the BT root. The py_trees_ros BehaviourTree
    will create its own internal node named /tree for introspection.
    """

    def __init__(self):
        super().__init__("bt_executor_main")

        tree_name = self.declare_parameter("tree", "test_navigation").value
        if tree_name not in TREE_FACTORIES:
            choices = ", ".join(TREE_FACTORIES)
            raise ValueError(f"tree must be one of: {choices}")

        self.declare_parameter("known_locations", "")
        self.known_locations = {}
        if tree_name in ("test_navigation", "gpsr"):
            self._load_known_locations()

        self.get_logger().info(f"[bt_executor] Selected tree: {tree_name}")
        root = TREE_FACTORIES[tree_name](self).root
        self.tree = py_trees_ros.trees.BehaviourTree(root)
        try:
            self.tree.setup(node=None, node_name="tree", timeout=15.0)
            result, = self.tree.node.set_parameters([
                Parameter("default_snapshot_stream", value=True),
            ])
            if not result.successful:
                self.get_logger().warn(f"Cannot enable tree snapshots: {result.reason}")
            else:
                self.get_logger().info("Tree introspection: /tree/snapshots")
        except Exception as e:
            self.get_logger().error(f"[bt_executor] Error in tree.setup(): {e}")

        self.get_logger().info("[bt_executor] Behavior Tree setup complete (introspection node: /tree)")

    def _load_known_locations(self):
        param_path = str(self.get_parameter("known_locations").value).strip()

        known_locations_file = self._resolve_known_locations_file(param_path)

        try:
            self.get_logger().info(f"[bt_executor] Loading known locations from: {known_locations_file}")

            with open(known_locations_file, "r") as f:
                data = yaml.safe_load(f) or {}

            self.known_locations = data if isinstance(data, dict) else {}
            self.get_logger().info(f"[bt_executor] Loaded known locations: {list(self.known_locations.keys())}")
        except Exception as e:
            self.get_logger().error(f"[bt_executor] Failed to load known locations file: {e}. Using empty dict.")
            self.known_locations = {}

    def _resolve_known_locations_file(self, override: str) -> str:
        """
        Resolve known locations yaml path.

        Priority:
          1) override from ROS param 'known_locations' (must exist)
          2) ~/.takeshi/rc_2025_known_locations.yaml
        """
        # 1) Explicit override
        if override:
            p = Path(os.path.expanduser(override))
            p = p if p.is_absolute() else (Path.cwd() / p).resolve()
            if not p.exists():
                raise FileNotFoundError(f"known_locations param points to missing file: {p}")
            return str(p)

        return str(Path.home() / ".takeshi" / "rc_2025_known_locations.yaml")

    def tick_tree(self):
        try:
            self.tree.tick()
        except Exception as e:
            self.get_logger().error(f"[bt_executor] Exception during BT tick: {e}")


def main(args=None):
    rclpy.init(args=args)

    try:
        node = BTExecutor()
    except ValueError as error:
        rclpy.logging.get_logger("bt_executor_main").error(str(error))
        rclpy.try_shutdown()
        return 1
    node.get_logger().info("[bt_executor] Starting Behavior Tree...")
    steps = " -> ".join(child.name for child in node.tree.root.decorated.children)
    node.get_logger().info(f"[bt_executor] Sequence: {steps}")

    executor = MultiThreadedExecutor()
    executor.add_node(node)

    # IMPORTANT: also spin the internal py_trees_ros node (/tree)
    if getattr(node.tree, "node", None) is not None:
        executor.add_node(node.tree.node)

    try:
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.05)
            node.tick_tree()
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.tree.shutdown()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
