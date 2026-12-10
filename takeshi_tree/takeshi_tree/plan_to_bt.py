"""Validate GPSR plans and translate them into behavior tree sequences."""

from inspect import signature

import py_trees

from takeshi_tree.skill_registry import SKILL_REGISTRY


def build_gpsr_tree(plan, node):
    """Validate every step before constructing any behavior."""
    if not isinstance(plan, dict):
        raise ValueError('GPSR plan must be a JSON object')

    steps = plan.get('steps')
    if not isinstance(steps, list) or not steps:
        raise ValueError("GPSR plan requires a non-empty 'steps' array")

    validated_steps = []
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            raise ValueError(f'GPSR step {index} must be an object')

        action = step.get('action')
        if not isinstance(action, str) or action not in SKILL_REGISTRY:
            raise ValueError(f'GPSR step {index}: unsupported action {action!r}')

        context = f'GPSR step {index} ({action})'
        args = step.get('args')
        if not isinstance(args, dict):
            raise ValueError(f"{context}: 'args' must be an object")

        builder = SKILL_REGISTRY[action]
        try:
            signature(builder).bind(node, **args)
        except TypeError as error:
            raise ValueError(f'{context}: {error}') from error

        if action == 'navigate_to':
            location = args['location']
            if not isinstance(location, str) or location not in node.known_locations:
                raise ValueError(f'{context}: unknown navigation location {location!r}')

        validated_steps.append((builder, args))

    root = py_trees.composites.Sequence(name='GPSR', memory=True)
    root.add_children([builder(node, **args) for builder, args in validated_steps])
    return root
