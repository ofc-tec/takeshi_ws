"""Single-frame COCO-17 geometry in image coordinates (x right, y down)."""

from dataclasses import dataclass
from math import atan2, degrees, hypot, isfinite
from statistics import median


@dataclass(frozen=True)
class Thresholds:
    lying_deg: float = 30.0       # torso inclination from horizontal
    sitting_deg: float = 125.0   # maximum bent hip or knee angle
    standing_deg: float = 150.0  # minimum straight hip and knee angles
    thigh_ratio: float = 0.35    # foreshortened thigh relative to shin
    raised_ratio: float = 0.12   # wrist height above shoulder / upper arm length
    resting_deg: float = 30.0    # ignore arms parallel to the torso toward the hip
    straight_deg: float = 150.0  # minimum pointing elbow angle
    pointing_deg: float = 25.0   # forearm inclination from horizontal


@dataclass(frozen=True)
class Person:
    index: int
    posture: str | None
    gestures: tuple[str, ...]


def vector(a, b):
    return b[0] - a[0], b[1] - a[1]


def inclination(v):
    return degrees(atan2(abs(v[1]), abs(v[0])))


def angle(a, b, c):
    if None in (a, b, c):
        return None
    x, y = vector(b, a)
    u, v = vector(b, c)
    if not hypot(x, y) or not hypot(u, v):
        return None
    return degrees(atan2(abs(x*v - y*u), x*u + y*v))


def posture(points, limits):
    torso, hips, knees, ratios = [], [], [], []
    for i in (5, 6):
        shoulder, hip, knee, ankle = (points[j] for j in (i, i+6, i+8, i+10))
        if shoulder and hip and shoulder != hip:
            torso.append(inclination(vector(shoulder, hip)))
        hip_angle = angle(shoulder, hip, knee)
        knee_angle = angle(hip, knee, ankle)
        if hip_angle is not None:
            hips.append(hip_angle)
        if knee_angle is not None:
            knees.append(knee_angle)
            ratios.append(hypot(*vector(hip, knee)) / hypot(*vector(knee, ankle)))
    if not torso:
        return None
    if median(torso) <= limits.lying_deg:
        return 'lying'
    if ratios and median(ratios) <= limits.thigh_ratio:
        return 'sitting'
    if any(values and median(values) <= limits.sitting_deg for values in (hips, knees)):
        return 'sitting'
    if hips and knees and min(median(hips), median(knees)) >= limits.standing_deg:
        return 'standing'
    return None


def gestures(points, limits):
    labels = []
    for i, side in ((5, 'left'), (6, 'right')):
        shoulder, elbow, wrist = points[i], points[i+2], points[i+4]
        if not shoulder or not wrist:
            continue
        # An arm resting along a horizontal torso is not pointing.
        arm_to_body = angle(points[i+6], shoulder, wrist)
        if arm_to_body is not None and arm_to_body < limits.resting_deg:
            continue
        bend = angle(shoulder, elbow, wrist)
        if bend is not None and bend >= limits.straight_deg:
            forearm = vector(elbow, wrist)
            if inclination(forearm) <= limits.pointing_deg:
                label = 'pointing_left' if forearm[0] < 0 else 'pointing_right'
                if label not in labels:
                    labels.append(label)
                continue
        scale = hypot(*vector(shoulder, elbow or wrist))
        if scale and shoulder[1] - wrist[1] > limits.raised_ratio * scale:
            labels.append('raising_' + side + '_arm')
            continue
    if any(label.startswith('raising_') for label in labels):
        labels.append('waving')
    return tuple(labels)


def classify(response, limits=Thresholds()):
    """Return one result per detection, preserving service order and missing joints."""
    if not response.success:
        raise ValueError(response.status)
    if response.used_3d:
        raise ValueError('Request pixel coordinates with want_3d=False')
    if len(response.keypoints) != 34 * response.num_people:
        raise ValueError('Expected 17 xy pairs per person')
    results = []
    for index in range(response.num_people):
        row = response.keypoints[index*34:(index+1)*34]
        points = [(x, y) if isfinite(x) and isfinite(y) and (x or y) else None
                  for x, y in zip(row[::2], row[1::2])]
        results.append(Person(index, posture(points, limits), gestures(points, limits)))
    return results
