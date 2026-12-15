"""Interpret a fresh object observation as a count."""

from functools import partial

import py_trees

from takeshi_tree.behaviors.count_detections import CountDetections
from takeshi_tree.counting_catalog import resolve_category, resolve_count_object
from takeshi_tree.trees.observe_objects import create_observation, observation_target


def create_count_objects(node, category, location):
    """Count matching detections from the requested area."""
    return prepare_count_objects(node, category, location)()


def prepare_count_objects(node, category, location, *, object_name=None):
    """Resolve one selector and the camera pose before allocating ROS resources."""
    if (category is None) == (object_name is None):
        raise ValueError("count_objects requires exactly one of 'category' or 'object'")
    if object_name is not None:
        selector = resolve_count_object(node.counting_catalog, object_name)
    else:
        selector = resolve_category(node.counting_catalog, category)
    target = observation_target(location)
    return partial(_build_count, node, selector, target)


def _build_count(node, category, target):
    return py_trees.composites.Sequence(
        name='CountObjects',
        memory=True,
        children=[create_observation(node, target), CountDetections(node, category)],
    )
