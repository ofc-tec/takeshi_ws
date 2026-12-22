"""One-shot /pose_detect client with optional per-person skeleton panels."""

from dataclasses import asdict

from .pose_classifier import Thresholds, classify


def draw_debug(response, people, path):
    import cv2
    import numpy as np

    canvas = np.full((max(1, len(people))*360, 540, 3), 32, np.uint8)
    for person in people:
        i = person.index
        panel = canvas[i*360:(i+1)*360]
        xy = np.array(response.keypoints[i*34:(i+1)*34]).reshape(17, 2)
        valid = np.isfinite(xy).all(axis=1) & (xy != 0).any(axis=1)
        labels = [f'#{i}  {person.posture or "unknown"}', ', '.join(person.gestures)]
        for line, label in enumerate(labels):
            cv2.putText(panel, label, (12, 24+24*line), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (240, 240, 240), 1, cv2.LINE_AA)
        if not valid.any():
            continue
        low, high = xy[valid].min(axis=0), xy[valid].max(axis=0)
        scale = min((500, 270) / np.maximum(high-low, 1))
        xy[valid] = (xy[valid] - (low+high)/2)*scale + (270, 205)
        pixels = {j: tuple(xy[j].astype(int)) for j in np.flatnonzero(valid)}
        for chain in ((5, 6, 12, 11, 5), (5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16)):
            for a, b in zip(chain, chain[1:]):
                if a in pixels and b in pixels:
                    cv2.line(panel, pixels[a], pixels[b], (180, 180, 180), 2)
        for j, point in pixels.items():
            cv2.circle(panel, point, 4, (60, 200, 255) if j % 2 else (255, 190, 70), -1)
    if not people:
        cv2.putText(canvas, 'No people', (20, 40), 0, 0.8, (255, 255, 255))
    if not cv2.imwrite(path, canvas):
        raise OSError(f'Cannot write {path}')


def main():
    import rclpy
    from robotino_interfaces.srv import PoseDetect

    rclpy.init()
    node = rclpy.create_node('pose_check')
    try:
        def param(name, default):
            return node.declare_parameter(name, default).value

        limits = Thresholds(**{k: param(k, v) for k, v in asdict(Thresholds()).items()})
        path = param('debug_path', '')
        client = node.create_client(PoseDetect, '/pose_detect')
        if not client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('/pose_detect unavailable')
        request = PoseDetect.Request(min_confidence=param('min_confidence', 0.3),
                                     want_3d=False, publish_debug=bool(path))
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=30.0)
        if not future.done():
            raise TimeoutError('/pose_detect timed out')
        response = future.result()
        people = classify(response, limits)
        node.get_logger().info(f'{len(people)} people')
        for person in people:
            node.get_logger().info(str(person))
        if path:
            draw_debug(response, people, path)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
