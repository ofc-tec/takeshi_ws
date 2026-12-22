from types import SimpleNamespace

import pytest

from takeshi_tree.pose_classifier import Person, Thresholds, classify
from takeshi_tree.pose_check import draw_debug


def body(changes=None):
    joints = [(float('nan'),)*2]*17
    joints[5:] = [(120, 60), (80, 60), (120, 90), (80, 90), (120, 120), (80, 120),
                  (120, 140), (80, 140), (120, 200), (80, 200), (120, 260), (80, 260)]
    for i, pair in (changes or {}).items():
        joints[i] = pair
    return joints


def response(*people):
    return SimpleNamespace(success=True, used_3d=False, num_people=len(people),
                           keypoints=[v for p in people for pair in p for v in pair])


def test_independent_people(tmp_path):
    standing = body({7: (130, 40), 9: (130, 10), 8: (50, 60), 10: (20, 60)})
    sitting = body({13: (180, 140), 14: (140, 140), 15: (180, 200), 16: (140, 200),
                    7: (150, 60), 9: (180, 60), 8: (70, 40), 10: (70, 10)})
    lying = [(y, x) for x, y in body()]
    data = response(standing, sitting, lying, [(0, 0)]*17)
    people = classify(data)
    assert people == [
        Person(0, 'standing', ('raising_left_arm', 'pointing_left', 'waving')),
        Person(1, 'sitting', ('pointing_right', 'raising_right_arm', 'waving')),
        Person(2, 'lying', ()),
        Person(3, None, ()),
    ]
    path = tmp_path / 'poses.png'
    draw_debug(data, people, str(path))
    assert path.stat().st_size > 0


def test_missing_joints_and_both_hands():
    person = body({7: (0, 0), 9: (120, 20), 10: (80, 20),
                   15: (0, 0), 16: (0, 0)})
    assert classify(response(person)) == [
        Person(0, None, ('raising_left_arm', 'raising_right_arm', 'waving'))]


def test_front_seated_and_threshold():
    data = response(body({13: (120, 150), 14: (80, 150)}))
    assert classify(data)[0].posture == 'sitting'
    assert classify(data, Thresholds(thigh_ratio=0.05))[0].posture == 'standing'


def test_bent_arm_and_shallow_point():
    assert classify(response(body({9: (160, 90)})))[0].gestures == ()
    arm = body({7: (150, 55), 9: (180, 50)})
    assert classify(response(arm))[0].gestures == ('pointing_right',)


def test_empty_invalid_and_failed():
    assert classify(response()) == []
    with pytest.raises(ValueError):
        classify(response([(1, 2)]))
    with pytest.raises(ValueError):
        classify(SimpleNamespace(success=False, status='no image'))
    with pytest.raises(ValueError):
        classify(SimpleNamespace(success=True, used_3d=True))
