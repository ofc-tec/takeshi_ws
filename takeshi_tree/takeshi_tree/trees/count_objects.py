"""Interpret a fresh object observation as a count."""

from functools import partial

import py_trees

from takeshi_tree.behaviors.count_detections import CountDetections
from takeshi_tree.counting_catalog import resolve_category
from takeshi_tree.trees.observe_objects import create_observation, observation_target


def create_count_objects(node, category, location):
    """Count matching detections from the requested area."""
    return prepare_count_objects(node, category, location)()


def prepare_count_objects(node, category, location):
    """Resolve the category and camera pose before allocating ROS resources."""
    target = observation_target(location)
    category = resolve_category(node.counting_catalog, category)
    return partial(_build_count, node, category, target)


def _build_count(node, category, target):
    return py_trees.composites.Sequence(
        name='CountObjects',
        memory=True,
        children=[create_observation(node, target), CountDetections(node, category)],
    )
