"""Builders for the GPSR skills available to the executor."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from inspect import signature

import py_trees

from takeshi_tree.behaviors.move_to_named_pose import MoveToNamedPose
from takeshi_tree.behaviors.navigate_to_known_location import NavToKnownLocation
from takeshi_tree.behaviors.report_results import ReportResults
from takeshi_tree.known_locations import navigation_pose
from takeshi_tree.trees.count_objects import prepare_count_objects
from takeshi_tree.trees.detect_object import prepare_detect_object


@dataclass
class GpsrPlanContext:
    """Effects established by preceding plan steps."""

    node: object
    has_observation: bool = False
    previous_destination: str | None = None


@dataclass(frozen=True)
class Skill:
    """A behavior builder and its plan-time contract."""

    prepare_step: Callable
    produces_observation: bool = False
    establishes_destination: bool = False

    def prepare(self, args, context):
        """Prepare a builder and record the planned effects for later skills."""
        signature(self.prepare_step).bind(context, **args)
        build = self.prepare_step(context, **args)
        context.has_observation |= self.produces_observation
        if not self.establishes_destination:
            context.previous_destination = None
        return build


def resolve_navigation_location(known_locations, location):
    """Resolve a destination against the configured locations."""
    if isinstance(location, str):
        if location in known_locations:
            return location
        location_id = '_'.join(location.casefold().split())
        if location_id in known_locations:
            return location_id
    raise ValueError(f'unknown navigation location {location!r}')


def _prepare_navigation(context, location):
    node = context.node
    destination = resolve_navigation_location(node.known_locations, location)
    pose = navigation_pose(node.known_locations, destination)
    context.previous_destination = destination
    return partial(create_navigation, node, destination, pose=pose)


def _prepare_count(context, category, location):
    return prepare_count_objects(context.node, category, location)


def _prepare_detection(context, object, location):
    return prepare_detect_object(context.node, object, location)


def _prepare_report(context):
    if not context.has_observation or context.previous_destination != 'gpsr_instruction_point':
        raise ValueError('requires an observation followed by a return to gpsr_instruction_point')
    return partial(ReportResults, context.node)


def create_navigation(node, location, *, pose=None):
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
                pose=pose,
            ),
        ],
    )


SKILL_REGISTRY = {
    'navigate_to': Skill(_prepare_navigation, establishes_destination=True),
    'count_objects': Skill(_prepare_count, produces_observation=True),
    'detect_object': Skill(_prepare_detection, produces_observation=True),
    'report_results': Skill(_prepare_report),
}


def skill_arguments():
    """Describe executable skills for the ROS planner's capability tool."""
    return {
        action: list(signature(skill.prepare_step).parameters)[1:]
        for action, skill in SKILL_REGISTRY.items()
    }

# TODO(student): say
# Implement speech output and resolve placeholders such as {count}
# from the blackboard.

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
