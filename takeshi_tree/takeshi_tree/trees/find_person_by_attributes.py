"""Search stationary head views for one person matching every constraint."""

from functools import partial
from operator import eq

import py_trees
from py_trees.common import Access, Status

from takeshi_tree.behaviors.scan_person import FIELDS, GARMENTS, ScanPerson
from takeshi_tree.shirt_color import COLORS
from takeshi_tree.trees.find_person import create_find_person


CHOICES = {
    'posture': {'standing', 'sitting', 'lying'},
    'gesture': {'raising_left_arm', 'raising_right_arm', 'pointing_left', 'pointing_right'},
    'top_color': COLORS,
    'top_type': GARMENTS,
}


def validate_filters(**filters):
    criteria = {}
    for key, value in filters.items():
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Expected non-empty {key}')
        value = ' '.join(value.casefold().split())
        if key == 'gesture':
            value = value.replace(' ', '_')
        if key == 'top_color' and value == 'grey':
            value = 'gray'
        if key == 'top_type' and value in ('t shirt', 'tshirt'):
            value = 't-shirt'
        if key == 'face_id':
            if value == 'unknown':
                raise ValueError('Expected a known face ID')
        elif value not in CHOICES[key]:
            raise ValueError(f'Unsupported {key}: {value}')
        criteria[key] = value
    if not criteria:
        raise ValueError('At least one person attribute is required')
    return criteria


def matches(scan, criteria):
    for key, expected in criteria.items():
        if key == 'gesture':
            if expected not in scan['gestures']:
                return False
        else:
            source = scan['clothing'] if key.startswith('top_') else scan
            actual = source.get(key)
            if not actual or actual.casefold() != expected:
                return False
    return True


class MatchView(py_trees.decorators.Decorator):
    """Convert empty, crowded and unmatched views into a continued search."""

    def __init__(self, node, location, criteria):
        scan = ScanPerson(node, use_face='face_id' in criteria,
                          use_clothing=bool({'top_color', 'top_type'} & criteria.keys()))
        super().__init__(name='MatchView', child=scan)
        self.location = location
        self.criteria = criteria
        self.bb = self.attach_blackboard_client()
        for key in ('person_scan', *FIELDS, 'human_tf', 'detection_result', 'search_report'):
            self.bb.register_key(key, Access.WRITE)

    def initialise(self):
        self.bb.unset('human_tf')
        self.bb.unset('search_report')

    def update(self):
        if self.decorated.status == Status.RUNNING:
            return Status.RUNNING
        if self.decorated.status == Status.FAILURE:
            if self.decorated.people_count in (None, 1):
                return Status.FAILURE
            found = False
        else:
            found = matches(self.bb.person_scan, self.criteria)
        self.bb.detection_result = ('person', self.location, found)
        if found:
            self.bb.search_report = f'I found a match in the {self.location}. {self.bb.person_report}'
        else:
            for key in ('person_scan', *FIELDS):
                self.bb.unset(key)
            self.bb.search_report = f'I could not confirm a match in the {self.location}.'
        return Status.SUCCESS


def create_attribute_search(node, location, criteria, require_match):
    search = create_find_person(node, location, observe=partial(MatchView, node, location, criteria))
    search.name = 'FindPersonByAttributes'
    if require_match:
        search.add_child(py_trees.behaviours.CheckBlackboardVariableValue(
            name='RequirePersonMatch',
            check=py_trees.common.ComparisonExpression(
                variable='detection_result', value=('person', location, True),
                operator=eq,
            ),
        ))
    return search
