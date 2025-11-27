"""Utility to visualize bounding boxes stored in a submission-style JSON file."""

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import cv2


def _load_detections(result_path: str) -> Dict[str, Dict[int, List[Tuple[int, int, int, int]]]]:
    with open(result_path, 'r', encoding='utf-8') as fh:
        payload = json.load(fh)

    indexed: Dict[str, Dict[int, List[Tuple[int, int, int, int]]]] = {}
    for entry in payload:
        video_id = entry.get('video_id')
        if not video_id:
            continue
        frame_map: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
        for detection in entry.get('detections', []):
            for bbox in detection.get('bboxes', []):
                try:
                    frame_idx = int(bbox['frame'])
                    box = (int(bbox['x1']), int(bbox['y1']), int(bbox['x2']), int(bbox['y2']))
                except (KeyError, TypeError, ValueError):
                    continue
                frame_map[frame_idx].append(box)
        indexed[video_id] = frame_map
    return indexed


def _resolve_video_path(samples_root: str, video_id: str) -> str:
    candidate = os.path.join(samples_root, video_id)
    if os.path.isdir(candidate):
        file_path = os.path.join(candidate, 'drone_video.mp4')
        if os.path.isfile(file_path):
            return file_path
    # Allow supplying a direct mp4 file inside the root
    direct_file = os.path.join(samples_root, video_id)
    if os.path.isfile(direct_file):
        return direct_file
    raise FileNotFoundError(f"Could not find video for {video_id} under {samples_root}")


def visualize(result_path: str, samples_root: str, wait: int = 1) -> None:
    detections = _load_detections(result_path)
    if not detections:
        raise RuntimeError('No detections found in the result file.')

    for video_id, frame_map in detections.items():
        try:
            video_path = _resolve_video_path(samples_root, video_id)
        except FileNotFoundError as exc:
            print(f"[warning] {exc}")
            continue

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[warning] Failed to open video: {video_path}")
            continue

        print(f"Visualizing {video_id} ({video_path}) - press 'q' to skip, space to pause")
        frame_idx = 0
        paused = False
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
                boxes = frame_map.get(frame_idx, [])
                for (x1, y1, x2, y2) in boxes:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{video_id} | frame {frame_idx} | boxes {len(boxes)}",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow('DEIMv2 Visualization', frame)
                frame_idx += 1

            key = cv2.waitKey(0 if paused else wait) & 0xFF
            if key in (ord('q'), 27):  # q or ESC to skip video
                break
            if key == ord(' '):
                paused = not paused

        cap.release()

    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Visualize DEIMv2 submission JSON on sample videos')
    parser.add_argument('--result', required=True, help='Path to submission JSON file')
    parser.add_argument('--samples-root', default='data/samples', help='Root directory containing sample folders')
    parser.add_argument('--wait', type=int, default=1, help='Delay (ms) between frames when playing (set 0 for step-through)')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    visualize(args.result, args.samples_root, wait=max(0, args.wait))
        