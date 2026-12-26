"""Search stationary head views for one person matching every constraint."""

from copy import deepcopy
from functools import partial
from operator import eq

import py_trees
from py_trees.common import Access, Status

from takeshi_tree.behaviors.scan_person import FIELDS, GARMENTS, ScanPerson
from takeshi_tree.shirt_color import COLORS
from takeshi_tree.behaviors.human_to_tf import HumanToTF
from takeshi_tree.behaviors.person_target import gaze
from takeshi_tree.trees import observe_objects
from takeshi_tree.trees.find_person import create_find_person, _ReportEmptyView
from tf2_ros import TransformException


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


class InspectCandidates(py_trees.decorators.Decorator):
    """Reuse the same head and scan clients for each candidate in this view."""

    def __init__(self, node, detector, criteria):
        self.detector = detector
        self.criteria = criteria
        self.head = observe_objects.MoveHead(name='LookAtHuman', node=node, server_wait_sec=0.0)
        self.scan = ScanPerson(node, use_face='face_id' in criteria,
                               use_clothing=bool({'top_color', 'top_type'} & criteria.keys()))
        self.scan.tf = detector.frames
        inspect = py_trees.composites.Sequence(
            name='InspectHuman', memory=True, children=[
                py_trees.behaviours.CheckBlackboardVariableExists(
                    name='HaveCandidate', variable_name='candidate_tf'),
                self.head, self.scan,
            ])
        super().__init__(name='SelectHumanByAttributes', child=inspect)
        self.bb = self.attach_blackboard_client()
        for key in ('person_scan', *FIELDS, 'human_tf', 'candidate_tf', 'detection_result', 'search_report'):
            self.bb.register_key(key, Access.WRITE)

    def initialise(self):
        self.remaining = iter(self.detector.candidates)
        self.advance()

    def advance(self):
        self.bb.unset('candidate_tf')
        self.failed = False
        self.scan.target = next(self.remaining, None)
        if self.scan.target is not None:
            try:
                self.head.target = gaze(self.detector.frames, self.scan.target)
                self.bb.candidate_tf = self.scan.target
            except TransformException as exc:
                self.detector.node.get_logger().warning(str(exc))
                self.failed = True

    def update(self):
        if self.decorated.status == Status.RUNNING:
            return Status.RUNNING
        location = self.detector.location
        if self.failed:
            return Status.FAILURE
        if self.scan.target is not None:
            if self.decorated.status == Status.FAILURE:
                if self.head.status != Status.SUCCESS or not self.scan.unmatched:
                    return Status.FAILURE
            elif matches(self.bb.person_scan, self.criteria):
                target = deepcopy(self.scan.target)
                target.child_frame_id = 'human'
                self.detector.frames.publish_tf(target)
                self.bb.human_tf = target
                self.bb.detection_result = ('person', location, True)
                self.bb.search_report = f'I found a match in the {location}. {self.bb.person_report}'
                return Status.SUCCESS
            self.advance()
            if self.scan.target is not None:
                return Status.RUNNING
        for key in ('person_scan', *FIELDS):
            self.bb.unset(key)
        self.bb.detection_result = ('person', location, False)
        self.bb.search_report = f'I could not confirm a match in the {location}.'
        return Status.SUCCESS

    def terminate(self, new_status):
        self.bb.unset('candidate_tf')


def candidate_view(node, location, criteria):
    detector = HumanToTF(node, location, collect=True)
    return py_trees.composites.Sequence(name='SearchCandidates', memory=True, children=[
        _ReportEmptyView(name='DetectHumans', child=detector),
        InspectCandidates(node, detector, criteria),
    ])


def create_attribute_search(node, location, criteria, require_match):
    search = create_find_person(node, location, observe=partial(candidate_view, node, location, criteria))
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
