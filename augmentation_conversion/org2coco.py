#!/usr/bin/env python3
"""
extract_frames_to_coco.py

Usage (example):
    python extract_frames_to_coco.py \
        --videos_dir /path/to/videos \
        --annotations /path/to/annotations.json \
        --output_dir /path/to/out \
        --single_class_name object

Supported annotation JSON schemas:

1. LIST-BASED (observing dataset):
[
  {
    "video_id": "Backpack_0",
    "annotations": [
      {
        "bboxes": [
          {"frame": 120, "x1": 10, "y1": 15, "x2": 200, "y2": 260},
          ...
        ]
      },
      ...
    ]
  },
  ...
]

2. DICT-BASED (legacy schema retained for backward compatibility):
{
  "video1.mp4": [
    {"frame": 10, "boxes": [[x1,y1,x2,y2], ...], "boxes_normalized": False, "labels": ["obj", ...]},
    {"frame": 50, "boxes": [[0.1,0.2,0.3,0.4], ...], "boxes_normalized": True}
  ],
  ...
}

- boxes: either pixel coordinates [x1,y1,x2,y2] or normalized [x1,y1,x2,y2] if boxes_normalized is True.
- labels: optional list same length as boxes; mapped via class_map if provided.
- All annotations are mapped to a single category. Use --single_class_name to control the name.
"""

import os
import json
import argparse
import cv2
from tqdm import tqdm

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg")

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def xyxy_to_xywh_pixels(box):
    x1, y1, x2, y2 = box
    x = float(x1)
    y = float(y1)
    w = float(x2) - float(x1)
    h = float(y2) - float(y1)
    if w < 0 or h < 0:
        raise ValueError(f"Invalid box w/h < 0: {box}")
    return [x, y, w, h]

def normalized_to_pixels(box, width, height):
    # box is [x1,y1,x2,y2] in 0..1 relative coords
    x1 = box[0] * width
    y1 = box[1] * height
    x2 = box[2] * width
    y2 = box[3] * height
    return [x1, y1, x2, y2]

def clip_box_to_image(box, width, height):
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(float(x1), float(width)))
    y1 = max(0.0, min(float(y1), float(height)))
    x2 = max(0.0, min(float(x2), float(width)))
    y2 = max(0.0, min(float(y2), float(height)))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]

def build_coco(categories_map):
    # categories_map: {name: id}
    cats = []
    for name, cid in sorted(categories_map.items(), key=lambda item: int(item[1])):
        cats.append({"id": int(cid), "name": str(name), "supercategory": "none"})
    return {
        "images": [],
        "annotations": [],
        "categories": cats
    }

def sanitize_component(value):
    if value is None:
        return "unknown"
    safe = str(value).replace(os.sep, "_")
    safe = safe.replace(" ", "_")
    return safe

def find_video_file(videos_dir, video_id):
    """Locate the corresponding video file given the dataset structure."""
    base_path = os.path.join(videos_dir, video_id)
    if os.path.isfile(base_path):
        return base_path

    for ext in VIDEO_EXTENSIONS:
        candidate = base_path + ext
        if os.path.isfile(candidate):
            return candidate

    if os.path.isdir(base_path):
        default_candidate = os.path.join(base_path, "drone_video.mp4")
        if os.path.isfile(default_candidate):
            return default_candidate

        for ext in VIDEO_EXTENSIONS:
            candidate = os.path.join(base_path, f"{video_id}{ext}")
            if os.path.isfile(candidate):
                return candidate

        for entry in sorted(os.listdir(base_path)):
            if entry.lower().endswith(tuple(ext.lower() for ext in VIDEO_EXTENSIONS)):
                candidate = os.path.join(base_path, entry)
                if os.path.isfile(candidate):
                    return candidate

    return None

def parse_annotations(raw_annotations):
    """Unify different annotation schemas into a common representation."""
    parsed = []

    if isinstance(raw_annotations, list):
        for item in raw_annotations:
            video_id = item.get("video_id")
            if not video_id:
                continue
            frames = {}
            for track in item.get("annotations", []):
                for bbox in track.get("bboxes", []):
                    try:
                        frame = int(bbox["frame"])
                        x1 = float(bbox["x1"])
                        y1 = float(bbox["y1"])
                        x2 = float(bbox["x2"])
                        y2 = float(bbox["y2"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    frames.setdefault(frame, []).append({
                        "coords": [x1, y1, x2, y2],
                        "normalized": False
                    })
            if frames:
                parsed.append({
                    "video_id": video_id,
                    "frames": frames
                })

    elif isinstance(raw_annotations, dict):
        for video_id, entries in raw_annotations.items():
            frames = {}
            for entry in entries:
                frame = int(entry.get("frame", entry.get("frame_number", 0)))
                boxes = entry.get("boxes", [])
                boxes_normalized = bool(entry.get("boxes_normalized", False))
                for coords in boxes:
                    frames.setdefault(frame, []).append({
                        "coords": coords,
                        "normalized": boxes_normalized
                    })
            if not frames:
                continue
            parsed.append({
                "video_id": video_id,
                "frames": frames
            })

    else:
        raise ValueError("Unsupported annotation format. Expected list or dict.")

    return parsed

def process(
    videos_dir,
    annotations,
    output_dir,
    class_map=None,
    image_prefix="img",
    max_frames_per_video=None,
    single_class_name="object",
):
    images_dir = os.path.join(output_dir, "images")
    anns_dir = os.path.join(output_dir, "annotations")
    ensure_dir(images_dir)
    ensure_dir(anns_dir)

    parsed_videos = parse_annotations(annotations)

    primary_name = single_class_name
    primary_id = 1

    if class_map is not None:
        normalized_map = {str(name): int(cid) for name, cid in class_map.items()}
        if not normalized_map:
            raise ValueError("class_map must contain at least one entry for binary conversion")
        primary_name, primary_id = next(iter(normalized_map.items()))
        if len(normalized_map) > 1:
            print("Warning: class_map contains multiple entries; only the first will be used for binary class conversion")
        class_map = {primary_name: primary_id}
    else:
        class_map = {primary_name: primary_id}

    coco = build_coco(class_map)
    fallback_category_id = int(primary_id)

    image_id = 1
    ann_id = 1

    for video_info in parsed_videos:
        video_name = video_info["video_id"]
        frames = video_info["frames"]

        video_path = find_video_file(videos_dir, video_name)
        if not video_path:
            print(f"Warning: video not found for '{video_name}' in {videos_dir} -> skipping")
            continue

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Warning: failed to open {video_path} -> skipping")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else None

        frame_numbers = sorted(frames.keys())
        if max_frames_per_video is not None:
            frame_numbers = frame_numbers[:max_frames_per_video]

        for frame_num in tqdm(frame_numbers, desc=f"Processing {video_name}", unit="frame"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                print(f"Warning: could not read frame {frame_num} from {video_name} (frame_count={total_frames})")
                continue

            h, w = frame.shape[:2]
            safe_video = sanitize_component(video_name)
            image_name = f"{image_prefix}_{safe_video}_{frame_num:06d}.jpg"
            image_path = os.path.join(images_dir, image_name)

            if not cv2.imwrite(image_path, frame):
                print(f"Warning: failed to write image {image_path}")
                continue

            coco_image_entry = {
                "id": image_id,
                "file_name": image_name,
                "width": w,
                "height": h,
                "video_id": video_name,
                "frame_id": int(frame_num)
            }
            coco["images"].append(coco_image_entry)

            boxes = frames.get(frame_num, [])
            for box_info in boxes:
                coords = box_info.get("coords", [])
                if len(coords) != 4:
                    continue
                normalized = bool(box_info.get("normalized", False))
                if normalized:
                    box_xyxy = normalized_to_pixels(coords, w, h)
                else:
                    box_xyxy = [float(c) for c in coords]

                clipped = clip_box_to_image(box_xyxy, w, h)
                if clipped is None:
                    print(f"Skipping degenerate box {coords} in {video_name} frame {frame_num}")
                    continue

                try:
                    bbox = xyxy_to_xywh_pixels(clipped)
                except Exception as exc:
                    print(f"Skipping invalid box {coords} in {video_name} frame {frame_num}: {exc}")
                    continue

                area = float(bbox[2] * bbox[3])

                category_id = fallback_category_id

                ann = {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [bbox[0], bbox[1], bbox[2], bbox[3]],
                    "area": area,
                    "iscrowd": 0,
                    "segmentation": []
                }
                coco["annotations"].append(ann)
                ann_id += 1

            image_id += 1

        cap.release()

    out_json = os.path.join(anns_dir, "instances_coco.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)

    print(f"Done. images: {len(coco['images'])}, annotations: {len(coco['annotations'])}")
    print(f"Images saved to: {images_dir}")
    print(f"COCO JSON saved to: {out_json}")

def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    parser = argparse.ArgumentParser(description="Extract annotated frames and produce COCO-format annotations.")
    parser.add_argument("--videos_dir", required=True, help="Directory containing video files (names must match keys in annotations)")
    parser.add_argument("--annotations", required=True, help="Path to annotation JSON (see docstring for schema)")
    parser.add_argument("--output_dir", required=True, help="Output directory for images and annotations")
    parser.add_argument("--class_map", required=False, help="JSON string mapping class names to ids (only the first entry will be used)")
    parser.add_argument("--image_prefix", default="img", help="Prefix for saved image filenames")
    parser.add_argument("--max_frames_per_video", type=int, default=None, help="Optional limit on number of frames extracted per video (useful for debugging)")
    parser.add_argument("--single_class_name", default="object", help="Name of the single class to assign to all annotations")

    args = parser.parse_args()

    annotations = load_json(args.annotations)
    class_map = None
    if args.class_map:
        class_map = json.loads(args.class_map)

    process(
        args.videos_dir,
        annotations,
        args.output_dir,
        class_map=class_map,
        image_prefix=args.image_prefix,
        max_frames_per_video=args.max_frames_per_video,
        single_class_name=args.single_class_name,
    )

if __name__ == "__main__":
    main()
