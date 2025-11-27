# from pathlib import Path

# from create_annotations import (
#     create_image_annotation,
#     create_annotation_from_yolo_format,
#     create_annotation_from_yolo_results_format,
#     coco_format,
# )
# import cv2
# import argparse
# import json
# import numpy as np
# import imagesize

#################################################
"""Convert YOLO txt annotations to the COCO format used in train_annotations_.json."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import imagesize

ALLOWED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
DEFAULT_CATEGORY_MAP: Dict[int, str] = {0: "object"}


@dataclass
class SplitConfig:
    name: str
    image_dir: Path
    label_dir: Path
    output_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert YOLO annotations inside split directories to COCO JSON."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=(Path(__file__).parent / "root" / "yolo_datasets" / "images"),
        help="Path that contains split/ and split_val/ directories.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["split", "split_val"],
        help="One or more split folder names to convert (default: split split_val).",
    )
    parser.add_argument(
        "--image-dir-name",
        default="image_caps_caps",
        help="Image subdirectory name found inside each split (default: image_caps_caps).",
    )
    parser.add_argument(
        "--label-dir-name",
        default="label_caps_caps",
        help="Label subdirectory name found inside each split (default: label_caps_caps).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory where the COCO json files will be written (default: CWD).",
    )
    parser.add_argument(
        "--output-template",
        default="{split}_annotations.json",
        help="Filename template for each split. Must contain '{split}'.",
    )
    parser.add_argument(
        "--category",
        action="append",
        default=[],
        metavar="ID:NAME",
        help="Optional mapping from class id to category name (e.g. 0:object).",
    )
    parser.add_argument(
        "--supercategory",
        default="none",
        help="Value stored in the supercategory field (default: none).",
    )
    return parser.parse_args()


def build_split_configs(args: argparse.Namespace) -> List[SplitConfig]:
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    if "{split}" not in args.output_template:
        raise ValueError("--output-template must contain '{split}' placeholder")

    configs: List[SplitConfig] = []
    for split in args.splits:
        image_dir = dataset_root / split / args.image_dir_name
        label_dir = dataset_root / split / args.label_dir_name
        output_path = output_dir / args.output_template.format(split=split)
        configs.append(
            SplitConfig(
                name=split,
                image_dir=image_dir,
                label_dir=label_dir,
                output_path=output_path,
            )
        )
    return configs


def parse_category_overrides(raw_entries: Sequence[str]) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    for entry in raw_entries:
        if ":" not in entry:
            raise ValueError(f"Invalid --category '{entry}', use the ID:NAME format")
        raw_id, name = entry.split(":", 1)
        raw_id = raw_id.strip()
        name = name.strip()
        if not raw_id:
            raise ValueError(f"Invalid category id in '{entry}'")
        mapping[int(raw_id)] = name or f"class_{raw_id}"
    return mapping


def find_image_for_label(label_path: Path, image_dir: Path) -> Optional[Path]:
    for extension in ALLOWED_IMAGE_EXTENSIONS:
        candidate = image_dir / f"{label_path.stem}{extension}"
        if candidate.exists():
            return candidate
    return None


def parse_video_and_frame_ids(stem: str) -> Tuple[str, int]:
    parts = stem.split("_")
    if len(parts) < 4 or parts[0] != "img":
        raise ValueError(f"Unexpected file naming scheme: {stem}")
    video_id = f"{parts[1]}_{parts[2]}"
    numeric = ''.join(ch for ch in parts[3] if ch.isdigit())
    if not numeric:
        raise ValueError(f"Unable to parse frame id from '{stem}'")
    return video_id, int(numeric)


def yolo_to_coco_bbox(
    x_center: float, y_center: float, width: float, height: float, image_w: int, image_h: int
) -> Tuple[float, float, float, float]:
    abs_w = max(0.0, width * image_w)
    abs_h = max(0.0, height * image_h)
    abs_x_center = x_center * image_w
    abs_y_center = y_center * image_h

    x_min = abs_x_center - abs_w / 2.0
    y_min = abs_y_center - abs_h / 2.0
    x_max = abs_x_center + abs_w / 2.0
    y_max = abs_y_center + abs_h / 2.0

    x_min = max(0.0, min(float(image_w), x_min))
    y_min = max(0.0, min(float(image_h), y_min))
    x_max = max(0.0, min(float(image_w), x_max))
    y_max = max(0.0, min(float(image_h), y_max))

    clipped_w = max(0.0, x_max - x_min)
    clipped_h = max(0.0, y_max - y_min)
    return x_min, y_min, clipped_w, clipped_h


def convert_split(
    config: SplitConfig,
    dataset_root: Path,
    category_name_map: Dict[int, str],
    supercategory: str,
) -> None:
    if not config.label_dir.exists():
        print(f"[WARN] Missing label directory: {config.label_dir}")
        return
    if not config.image_dir.exists():
        print(f"[WARN] Missing image directory: {config.image_dir}")
        return

    label_files = sorted(config.label_dir.glob("*.txt"))
    if not label_files:
        print(f"[WARN] No label files found inside {config.label_dir}")
        return

    coco = {"images": [], "annotations": [], "categories": []}
    seen_classes: Set[int] = set()
    image_id = 1
    annotation_id = 1

    for label_file in label_files:
        image_path = find_image_for_label(label_file, config.image_dir)
        if image_path is None:
            print(f"[WARN] Could not locate image for {label_file.name}, skipping")
            continue

        width, height = imagesize.get(str(image_path))
        if width == 0 or height == 0:
            print(f"[WARN] Unable to read size for {image_path}, skipping")
            continue

        try:
            video_id, frame_id = parse_video_and_frame_ids(image_path.stem)
        except ValueError as exc:
            print(f"[WARN] {exc}, skipping {image_path.name}")
            continue

        try:
            relative_file_name = str(image_path.resolve().relative_to(dataset_root))
        except ValueError:
            relative_file_name = image_path.name
        coco["images"].append(
            {
                "id": image_id,
                "file_name": relative_file_name.replace("\\", "/"),
                "width": width,
                "height": height,
                "video_id": video_id,
                "frame_id": frame_id,
            }
        )

        with label_file.open("r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle.readlines() if line.strip()]

        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                print(f"[WARN] Malformed annotation '{line}' in {label_file.name}")
                continue
            class_id = int(parts[0])
            x_center, y_center, box_w, box_h = map(float, parts[1:5])
            bbox = yolo_to_coco_bbox(x_center, y_center, box_w, box_h, width, height)
            if bbox[2] <= 0 or bbox[3] <= 0:
                continue
            seen_classes.add(class_id)
            area = bbox[2] * bbox[3]
            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": class_id,
                    "bbox": [round(value, 6) for value in bbox],
                    "area": round(area, 6),
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            annotation_id += 1

        image_id += 1

    if not coco["images"]:
        print(f"[WARN] No images were converted for split '{config.name}'")
        return

    if not seen_classes:
        seen_classes = set(category_name_map.keys()) or set(DEFAULT_CATEGORY_MAP.keys())

    for class_id in sorted(seen_classes):
        name = category_name_map.get(class_id, DEFAULT_CATEGORY_MAP.get(class_id, f"class_{class_id}"))
        coco["categories"].append(
            {
                "id": class_id,
                "name": name,
                "supercategory": supercategory,
            }
        )

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    with config.output_path.open("w", encoding="utf-8") as handle:
        json.dump(coco, handle, indent=2)

    print(
        f"[INFO] Wrote {config.output_path} | images: {len(coco['images'])} | "
        f"annotations: {len(coco['annotations'])}"
    )


def main() -> None:
    args = parse_args()
    category_name_map = DEFAULT_CATEGORY_MAP.copy()
    category_name_map.update(parse_category_overrides(args.category))
    configs = build_split_configs(args)

    for config in configs:
        convert_split(config, args.dataset_root.resolve(), category_name_map, args.supercategory)


if __name__ == "__main__":
    main()