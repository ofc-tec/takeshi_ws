"""Builders for the GPSR skills available to the executor."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from inspect import signature
from pathlib import Path
from xml.etree import ElementTree

from ament_index_python.packages import get_package_share_directory
import py_trees

from takeshi_tree.behaviors.approach_person import ApproachPerson
from takeshi_tree.behaviors.classify_pose import ClassifyPose, LABELS
from takeshi_tree.behaviors.gpsr_speech import Say, validate_text
from takeshi_tree.behaviors.move_to_named_pose import MoveToNamedPose
from takeshi_tree.behaviors.navigate_to_known_location import NavToKnownLocation
from takeshi_tree.behaviors.report_results import ReportResults
from takeshi_tree.known_locations import navigation_pose
from takeshi_tree.trees.count_objects import prepare_count_objects
from takeshi_tree.trees.detect_object import prepare_detect_object
from takeshi_tree.trees.find_person import create_find_person
from takeshi_tree.trees.observe_objects import observation_target
from takeshi_tree.trees.grasping_tree import ARM_JOINTS, create_grasping_subtree


@dataclass
class GpsrPlanContext:
    """Effects established by preceding plan steps."""

    node: object
    speech_fields: set[str] = field(default_factory=set)
    has_observation: bool = False
    person_just_detected: bool = False
    previous_destination: str | None = None


@dataclass(frozen=True)
class Skill:
    """A behavior builder and its plan-time contract."""

    prepare_step: Callable
    produces_observation: bool = False
    locates_person: bool = False
    establishes_destination: bool = False
    speech_outputs: tuple[str, ...] = ()

    def prepare(self, args, context):
        """Prepare a builder and record the planned effects for later skills."""
        signature(self.prepare_step).bind(context, **args)
        build = self.prepare_step(context, **args)
        if self.produces_observation:
            context.speech_fields.difference_update({'count', 'count_label'})
        context.speech_fields.update(self.speech_outputs)
        context.person_just_detected = self.locates_person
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


def _prepare_count(context, location, *, category=None, object=None):
    return prepare_count_objects(context.node, category, location, object_name=object)


def _prepare_detection(context, object, location):
    return prepare_detect_object(context.node, object, location)


def _prepare_pose(context, label):
    if not isinstance(label, str) or label not in LABELS:
        raise ValueError(f"expected a pose label from {', '.join(LABELS)}")
    return partial(ClassifyPose, context.node, label)


def _prepare_person_detection(context, location):
    """Scan known rooms and retain single-view searches at specific furniture."""
    if isinstance(location, str) and '_'.join(location.casefold().split()) in context.node.known_locations:
        room = resolve_navigation_location(context.node.known_locations, location)
        return partial(create_find_person, context.node, room.replace('_', ' '))
    return partial(create_find_person, context.node, location, observation_target(location))


def _prepare_approach(context):
    if not context.person_just_detected:
        raise ValueError('approach_person must immediately follow detect_person')
    return partial(ApproachPerson, context.node)


def _prepare_grasp(context, object):
    """Require a named pickup target before constructing a grasp subtree."""
    if not isinstance(object, str) or not object.strip() or object.strip().casefold() == 'any':
        raise ValueError('grasp requires a named object')
    return partial(create_grasping_subtree, context.node, target_object=object.strip())


def _prepare_give(context):
    """Use the HSR's configured neutral arm pose for the temporary handover."""
    try:
        config = Path(get_package_share_directory('hsrb_moveit_config'))
        root = ElementTree.parse(config / 'config' / 'hsrb.srdf').getroot()
        joints = {
            joint.attrib['name']: float(joint.attrib['value'])
            for joint in root.findall("./group_state[@name='neutral'][@group='arm']/joint")
            if joint.get('name') in ARM_JOINTS
        }
    except (OSError, LookupError, ElementTree.ParseError, ValueError) as error:
        raise ValueError(f'cannot load the neutral arm pose: {error}') from error
    if joints.keys() != set(ARM_JOINTS):
        raise ValueError('neutral arm pose is missing actuated arm joints')

    # TODO: Present the object, confirm the recipient is ready, and release it.
    return partial(
        MoveToNamedPose, 'Give', context.node, group='arm', target='neutral',
        joint_target=joints.copy, server_wait_sec=0.0,
    )


def _prepare_say(context, text):
    validate_text(text, context.speech_fields)
    return partial(Say, context.node, text)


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
    'say': Skill(_prepare_say),
    'navigate_to': Skill(_prepare_navigation, establishes_destination=True),
    'count_objects': Skill(
        _prepare_count, produces_observation=True, speech_outputs=('count', 'count_label'),
    ),
    'detect_object': Skill(_prepare_detection, produces_observation=True),
    'classify_pose': Skill(
        _prepare_pose, produces_observation=True, speech_outputs=('count', 'count_label'),
    ),
    'detect_person': Skill(_prepare_person_detection, produces_observation=True, locates_person=True),
    'approach_person': Skill(_prepare_approach),
    'grasp': Skill(_prepare_grasp),
    'give': Skill(_prepare_give),
    'report_results': Skill(_prepare_report),
}


def skill_arguments():
    """Describe executable skills for the ROS planner's capability tool."""
    return {
        action: list(signature(skill.prepare_step).parameters)[1:]
        for action, skill in SKILL_REGISTRY.items()
    }

# TODO(student): release
# Implement object release and placement.

# TODO(student): follow_person
# Implement person following.

# TODO(student): listen
# Implement speech recognition.

# TODO(student): Add a Known Areas Manager ROS 2 service to provide calibrated
# observation poses and area capabilities from known_areas.yaml.
