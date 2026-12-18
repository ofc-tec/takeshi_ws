"""Run a GPSR plan with the Takeshi behavior tree executor."""

import json
from pathlib import Path
import time

import py_trees
import py_trees_ros
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter

from takeshi_tree.plan_to_bt import build_gpsr_tree
from takeshi_tree.counting_catalog import configure_counting_catalog
from takeshi_tree.known_locations import DEFAULT_KNOWN_LOCATIONS, load_known_locations


DEFAULT_PLAN = {'steps': [
    {'action': 'navigate_to', 'args': {'location': 'living_room'}},
    {'action': 'count_objects', 'args': {'category': 'fruit', 'location': 'table'}},
    {'action': 'navigate_to', 'args': {'location': 'gpsr_instruction_point'}},
]}


def main(args=None):
    """Load and execute a GPSR plan once, keeping snapshots available."""
    rclpy.init(args=args)
    node = Node('gpsr_task_manager')
    executor = MultiThreadedExecutor()
    tree = None
    try:
        locations_file = node.declare_parameter(
            'known_locations', DEFAULT_KNOWN_LOCATIONS,
        ).value
        plan_file = node.declare_parameter('plan_file', '').value
        node.counting_catalog = configure_counting_catalog(node)
        node.known_locations = load_known_locations(locations_file)
        plan = (
            json.loads(Path(plan_file).expanduser().read_text(encoding='utf-8'))
            if plan_file else DEFAULT_PLAN
        )
        sequence = build_gpsr_tree(plan, node)
        root = py_trees.decorators.OneShot(
            name='ROOT', child=sequence, policy=py_trees.common.OneShotPolicy.ON_COMPLETION,
        )
        tree = py_trees_ros.trees.BehaviourTree(root)
        tree.setup(node_name='tree', timeout=15.0)
        tree.node.set_parameters([Parameter('default_snapshot_stream', value=True)])
        executor.add_node(node)
        executor.add_node(tree.node)

        steps = ' -> '.join(step.name for step in sequence.children)
        node.get_logger().info(f'GPSR steps: {steps}')
        reported = False
        # Limit tree ticks to 20 Hz without throttling /tf and /clock callbacks.
        next_tick = time.monotonic()
        while rclpy.ok():
            remaining = next_tick - time.monotonic()
            executor.spin_once(timeout_sec=max(0.0, remaining))
            if time.monotonic() < next_tick:
                continue
            next_tick = time.monotonic() + 0.05
            tree.tick()
            if not reported and root.final_status is not None:
                reported = True
                node.get_logger().info(f'GPSR finished with {root.final_status.name}')
                if py_trees.blackboard.Blackboard.exists('count'):
                    count = py_trees.blackboard.Blackboard.get('count')
                    node.get_logger().info(f'count = {count}')
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
        node.get_logger().error(str(error))
        return 1
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        if tree is not None:
            tree.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
