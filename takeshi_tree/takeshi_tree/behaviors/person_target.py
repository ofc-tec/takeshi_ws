"""Associate a map snapshot with a skeleton in the registered RGB image."""

from math import atan2, hypot, isfinite

from geometry_msgs.msg import Point, PointStamped
from rclpy.time import Time
from sensor_msgs.msg import Image


def point(target):
    t = target.transform.translation
    return PointStamped(header=target.header, point=Point(x=t.x, y=t.y, z=t.z))


def gaze(frames, target):
    p = frames.transform_point(point(target), 'base_link').point
    origin = frames.get_tf('head_pan_link', 'base_link').transform.translation
    x, y, z = p.x-origin.x, p.y-origin.y, p.z-origin.z
    return atan2(y, x), max(-1.57, min(0.52, atan2(z, hypot(x, y))))


def project(frames, target, info, stamp):
    p = frames.transform_point(point(target), info.header.frame_id, when=Time.from_msg(stamp)).point
    if p.z <= 0 or info.k[0] <= 0 or info.k[4] <= 0:
        raise ValueError('Invalid camera projection')
    return info.k[0]*p.x/p.z + info.k[2], info.k[4]*p.y/p.z + info.k[5]


def torso(pose, index):
    row = pose.keypoints[index*34:(index+1)*34]
    return [(row[2*i], row[2*i+1]) for i in (5, 6, 11, 12)
            if all(isfinite(v) and v > 0 for v in row[2*i:2*i+2])]


def select_pose(pose, pixel):
    """Require a unique torso near the projected YOLO center."""
    matches = []
    for i in range(pose.num_people):
        points = torso(pose, i)
        if len(points) < 2:
            continue
        xs, ys = zip(*points)
        width, height = max(xs)-min(xs), max(ys)-min(ys)
        x, y = pixel
        margin = max(width, height) * 0.35
        if (min(xs)-margin <= x <= max(xs)+margin and
                min(ys)-margin <= y <= max(ys)+margin):
            matches.append(i)
    return matches[0] if len(matches) == 1 else None


def clothing_crop(frame, pose, index):
    """Restrict clothing inference to the selected torso."""
    xs, ys = zip(*torso(pose, index))
    pad = int(max(max(xs)-min(xs), max(ys)-min(ys)) * 0.2)
    l, r = max(0, int(min(xs))-pad), min(frame.width, int(max(xs))+pad)
    t, b = max(0, int(min(ys))-pad), min(frame.height, int(max(ys))+pad)
    channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4}.get(frame.encoding)
    if not channels or l >= r or t >= b:
        return None
    if any(l <= x < r and t <= y < b for j in range(pose.num_people)
           if j != index for x, y in torso(pose, j)):
        return None
    data = b''.join(bytes(frame.data[y*frame.step+l*channels:y*frame.step+r*channels])
                    for y in range(t, b))
    return Image(header=frame.header, encoding=frame.encoding, is_bigendian=frame.is_bigendian,
                 width=r-l, height=b-t, step=(r-l)*channels, data=data)
