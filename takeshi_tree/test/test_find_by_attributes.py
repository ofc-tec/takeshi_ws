"""Exercise the actual search tree with scripted head views."""

import json
from pathlib import Path
from unittest.mock import Mock

import py_trees
from py_trees.common import Status
import pytest

from takeshi_tree.plan_to_bt import build_gpsr_tree, prepare_gpsr_plan
from takeshi_tree.trees import find_person_by_attributes as search, observe_objects


@pytest.fixture
def node():
    result = Mock()
    result.known_locations = {'kitchen': {'x': 0, 'y': 1}, 'gpsr_instruction_point': {'x': 2, 'y': 3}}
    return result


def step(**kwargs):
    return {'action': 'find_person_by_attributes', 'args': {'location': 'kitchen', **kwargs}}


@pytest.mark.parametrize('filters', [
    {}, {'top_color': 'unknown'}, {'face_id': 'unknown'}, {'gesture': 'running'},
    {'posture': 'standing', 'require_match': 'false'}, {'top_type': 'hat'},
])
def test_invalid(node, filters):
    with pytest.raises(ValueError):
        prepare_gpsr_plan({'steps': [step(**filters)]}, node)


def test_contract(node):
    plan = json.loads((Path(__file__).parents[1] / 'examples/gpsr_find_by_attributes.json').read_text())
    prepare_gpsr_plan(plan, node)
    with pytest.raises(ValueError, match='immediately follow'):
        prepare_gpsr_plan({'steps': [step(face_id='Ana'), {'action': 'approach_person', 'args': {}}]}, node)
    with pytest.raises(ValueError, match='person_report'):
        prepare_gpsr_plan({'steps': [step(face_id='Ana', require_match=False),
                                    {'action': 'say', 'args': {'text': '{person_report}'}}]}, node)


def test_all_filters():
    criteria = search.validate_filters(face_id='Ana', top_color='Grey', top_type='T shirt',
                                       gesture='raising right arm', posture='standing')
    scan = {'face_id': 'ANA', 'gestures': ['raising_right_arm'], 'posture': 'standing',
            'clothing': {'top_color': 'gray', 'top_type': 't-shirt'}}
    assert search.matches(scan, criteria)
    scan['clothing']['top_color'] = None
    assert not search.matches(scan, criteria)


@pytest.mark.parametrize('views,required,status,expected', [
    (['blue', 'red', 'blue'], True, Status.SUCCESS, 2),
    ([0, 2, 'red'], True, Status.SUCCESS, 3),
    (['red', 0, 0], True, Status.SUCCESS, 1),
    ([0, 'blue', 2], False, Status.SUCCESS, 3),
    ([0, 'blue', 2], True, Status.FAILURE, 3),
    ([None, 'red', 0], False, Status.FAILURE, 1),
])
def test_views(monkeypatch, node, views, required, status, expected):
    seen = []

    class Scan(py_trees.behaviour.Behaviour):
        def __init__(self, node, **options):
            super().__init__('TestScan')
            assert options == {'use_face': False, 'use_clothing': True}

        def update(self):
            color = views[len(seen)]
            seen.append(color)
            if not isinstance(color, str):
                self.people_count = color
                return Status.FAILURE
            py_trees.blackboard.Blackboard.set('person_scan', {'clothing': {'top_color': color}})
            py_trees.blackboard.Blackboard.set('person_report', color)
            return Status.SUCCESS

    monkeypatch.setattr(search, 'ScanPerson', Scan)
    monkeypatch.setattr(observe_objects, 'MoveHead', lambda **kw: py_trees.behaviours.Success('Head'))
    tree = build_gpsr_tree({'steps': [step(top_color='red', require_match=required)]}, node)
    tree.tick_once()
    assert tree.status == status
    assert len(seen) == expected
    if status == Status.SUCCESS:
        report = py_trees.blackboard.Blackboard.get('search_report')
        assert ('found a match' in report) == ('red' in seen)
        assert py_trees.blackboard.Blackboard.exists('person_scan') == ('red' in seen)
