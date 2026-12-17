"""Build an object search from a shared observation."""

from functools import partial

import py_trees

from takeshi_tree.behaviors.detection_result import FindDetection
from takeshi_tree.counting_catalog import spoken_label
from takeshi_tree.trees.observe_objects import create_observation, observation_target


def create_detect_object(node, object, location):
    """Build an observation and search for direct callers."""
    return prepare_detect_object(node, object, location)()


def prepare_detect_object(node, object, location, *, name='DetectObject'):
    """Resolve the observation pose and normalize the requested object label."""
    target = observation_target(location)
    if not isinstance(object, str) or not spoken_label(object):
        raise ValueError('detect_object requires a non-empty object name')
    return partial(_build_detection, node, spoken_label(object), spoken_label(location), target, name)


def _build_detection(node, object_name, location, target, name):
    result = FindDetection(node, object_name, location)
    return py_trees.composites.Sequence(
        name=name,
        memory=True,
        children=[create_observation(node, target), result],
    )
