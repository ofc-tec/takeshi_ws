"""Builders for the GPSR skills available to the executor."""

import py_trees

from takeshi_tree.behaviors.move_to_named_pose import MoveToNamedPose
from takeshi_tree.behaviors.navigate_to_known_location import NavToKnownLocation
from takeshi_tree.trees.count_objects import create_count_objects


def create_navigation(node, location):
    """Move the arm to go before navigating to a known location."""
    name = f'NavigateTo_{location}'
    return py_trees.composites.Sequence(
        name=name,
        memory=True,
        children=[
            MoveToNamedPose(
                name='ArmGo', node=node, group='arm', target='go', server_wait_sec=0.0,
            ),
            NavToKnownLocation(
                name=f'DriveTo_{location}',
                node=node,
                location_name=location,
                timeout_sec=120.0,
                server_wait_sec=0.0,
            ),
        ],
    )


SKILL_REGISTRY = {
    'navigate_to': create_navigation,
    'count_objects': create_count_objects,
}

# TODO(student): say
# Implement speech output and resolve placeholders such as {count}
# from the blackboard.

# TODO(student): detect_object
# Build a reusable object detection subtree.

# TODO(student): detect_person
# Build a reusable human detection subtree.

# TODO(student): grasp
# Integrate the existing grasping subtree.

# TODO(student): release
# Implement object release and placement.

# TODO(student): follow_person
# Implement person following.

# TODO(student): listen
# Implement speech recognition.

# TODO(student): Add a Known Areas Manager ROS 2 service to provide calibrated
# observation poses and area capabilities from known_areas.yaml.
