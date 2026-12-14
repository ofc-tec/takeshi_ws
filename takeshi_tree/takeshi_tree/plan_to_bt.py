"""GPSR adapter for the generic plan factory."""

from takeshi_tree.plan_factory import build_plan_tree, prepare_plan
from takeshi_tree.skill_registry import GpsrPlanContext, SKILL_REGISTRY


def prepare_gpsr_plan(plan, node):
    """Validate the GPSR plan without creating ROS resources."""
    return prepare_plan(plan, SKILL_REGISTRY, GpsrPlanContext(node), name='GPSR')


def build_gpsr_tree(plan, node):
    """Build the validated GPSR plan on the executor's node."""
    return build_plan_tree(plan, SKILL_REGISTRY, GpsrPlanContext(node), name='GPSR')
