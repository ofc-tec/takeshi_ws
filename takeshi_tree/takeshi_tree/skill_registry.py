"""Builders for the GPSR skills available to the executor."""

from takeshi_tree.behaviors.navigate_to_known_location import NavToKnownLocation


def create_navigation(node, location):
    """Create a navigation behavior using the executor's ROS node."""
    return NavToKnownLocation(
        name=f'NavigateTo_{location}',
        node=node,
        location_name=location,
        timeout_sec=120.0,
    )


SKILL_REGISTRY = {
    'navigate_to': create_navigation,
}

# TODO(student): count_objects
# Reuse MoveHead and YOLO, count detections matching the category, and
# store the integer result on the shared blackboard.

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
