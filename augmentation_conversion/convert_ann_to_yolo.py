#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Extract prediction results from COCO format to YOLO format."""

import json
import sys
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH     = PROJECT_ROOT / "src"
if SRC_PATH.exists() and str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import mon

data_dir = mon.Path("")

# ----- Utils -----
def get_image_id(filename: str) -> int:
    filename     = mon.Path(filename).stem
    scene_list   = ["M", "A", "E", "N"]
    camera_index = int(filename.split("_")[0].split("camera")[1])
    scene_index  = scene_list.index(filename.split("_")[1])
    frame_index  = int(filename.split("_")[2])
    image_id     = int(str(camera_index) + str(scene_index) + str(frame_index))
    return int(image_id)


def load_annotations(json_file: mon.Path) -> tuple[list[dict], dict[str, dict]]:
    """Return annotation list and metadata indexed by filename."""
    with open(str(json_file), "r") as f:
        data = json.load(f)

    if isinstance(data, dict):
        annotations = data.get("annotations", [])
        images      = data.get("images", [])
    elif isinstance(data, list):
        annotations = data
        images      = []
    else:
        raise TypeError("Unsupported annotation file structure")

    image_meta = {}
    for img in images:
        file_name = img.get("file_name")
        if not file_name:
            continue
        image_meta[file_name] = img

    return annotations, image_meta

# ----- Convert -----
def convert_ann_to_yolo(data: str, split: str, label: str):
    base_path = mon.Path(data)
    if not base_path.is_absolute():
        base_path = data_dir / base_path

    image_dir = base_path / split / "image"
    json_file = base_path / split / f"{label}.json"
    label_dir = base_path / split / f"{label}"

    if not image_dir.exists():
        raise FileNotFoundError(f"[image_dir] does not exist: {image_dir}.")
    if not json_file.exists():
        raise FileNotFoundError(f"[json_file] does not exist: {json_file}.")

    annotations, image_meta = load_annotations(json_file)
    anns_by_image = defaultdict(list)
    for ann in annotations:
        anns_by_image[ann["image_id"]].append(ann)

    # Map image_id with image_file
    image_files = sorted([f for f in list(image_dir.rglob("*")) if f.is_image_file()])
    with mon.create_progress_bar() as pbar:
        for i, image_file in pbar.track(
            sequence    = enumerate(image_files),
            total       = len(image_files),
            description = f"[bright_yellow]Processing"
        ):
            h, w, _    = mon.read_image_shape(image_file)
            image_name = image_file.name
            meta       = image_meta.get(image_name)

            if meta is not None:
                image_id = meta.get("id")
                h        = meta.get("height", h)
                w        = meta.get("width", w)
            else:
                image_id = get_image_id(image_file)

            anns = anns_by_image.get(image_id, [])

            label_file = label_dir / f"{image_file.stem}.txt"
            label_file.parent.mkdir(parents=True, exist_ok=True)
            with open(label_file, "w") as f:
                for ann in anns:
                    # Convert bbox to YOLO format
                    c  = ann["category_id"]
                    b  = ann["bbox"]
                    s  = ann.get("score", 1.0)
                    b0 = (b[0] + b[2] / 2) / w
                    b1 = (b[1] + b[3] / 2) / h
                    b2 = b[2] / w
                    b3 = b[3] / h
                    # Write to label file in YOLO format
                    f.write(f"{c} {b0:.32f} {b1:.32f} {b2:.32f} {b3:.32f} {s:.32f}\n")


# ----- Main -----
if __name__ == "__main__":
 convert_ann_to_yolo(
        data="/root/root/Downloads/ZAIC/observing/train/coco_binary_sample",
        split="split/val",
        label="label"
    )
    # /workspace/aic25_track_04/root/Downloads/ZAIC/observing/train/coco_binary_sample/split/train/image