"""Search a room using the existing YOLO person class."""

from operator import eq

import py_trees

from takeshi_tree.behaviors.human_to_tf import HumanToTF
from takeshi_tree.trees import observe_objects


class _ReportEmptyView(py_trees.decorators.Decorator):
    """Allow a clean timeout to advance the scan, preserving sensor errors."""

    def update(self):
        if self.decorated.status == py_trees.common.Status.FAILURE and self.decorated.empty_view:
            return py_trees.common.Status.SUCCESS
        return self.decorated.status


def create_find_person(node, location, target=None, *, observe=None):
    """Scan rooms or use one configured view at furniture."""
    search = py_trees.composites.Sequence(name='FindPerson', memory=True)
    views = [('Forward', target)] if target is not None else [
        ('Forward', [0.0, 0.0]), ('Left', [0.75, 0.0]), ('Right', [-0.75, 0.0]),
    ]
    for direction, angles in views:
        look = py_trees.composites.Sequence(
            name=f'Look{direction}', memory=True,
            children=[
                observe_objects._InitObservationBlackboard(),
                observe_objects.MoveHead(
                    name='MoveHead', node=node, target=angles, server_wait_sec=0.0,
                ),
                observe() if observe else _ReportEmptyView(
                    name='ObservePeople', child=HumanToTF(node, location),
                ),
            ],
        )
        if direction == 'Forward':
            search.add_child(look)
            continue
        # Only skip a view on a positive result. A failed observation must
        # abort the search, otherwise a camera failure could become a miss.
        found = py_trees.behaviours.CheckBlackboardVariableValue(
            name='AlreadyFound',
            check=py_trees.common.ComparisonExpression(
                variable='detection_result', value=('person', location, True), operator=eq,
            ),
        )
        search.add_child(py_trees.composites.Selector(
            name=f'Search{direction}', memory=True, children=[found, look],
        ))
    return search
