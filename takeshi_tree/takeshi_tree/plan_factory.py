"""Prepare declarative plans and build behavior trees from an injected registry."""

import py_trees


def prepare_plan(plan, registry, context, *, name):
    """Validate every step before constructing any behavior."""
    if not isinstance(plan, dict):
        raise ValueError(f'{name} plan must be a JSON object')

    steps = plan.get('steps')
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{name} plan requires a non-empty 'steps' array")

    validated_steps = []
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            raise ValueError(f'{name} step {index} must be an object')

        action = step.get('action')
        if not isinstance(action, str) or action not in registry:
            raise ValueError(f'{name} step {index}: unsupported action {action!r}')

        step_context = f'{name} step {index} ({action})'
        args = step.get('args')
        if not isinstance(args, dict):
            raise ValueError(f"{step_context}: 'args' must be an object")

        skill = registry[action]
        try:
            build = skill.prepare(args, context)
        except (TypeError, ValueError) as error:
            raise ValueError(f'{step_context}: {error}') from error
        validated_steps.append(build)
    return validated_steps


def build_plan_tree(plan, registry, context, *, name):
    """Build a sequence only after the full plan has been validated."""
    validated_steps = prepare_plan(plan, registry, context, name=name)
    root = py_trees.composites.Sequence(name=name, memory=True)
    root.add_children([build() for build in validated_steps])
    return root
