#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""CAPS: Cut-And-Paste Augmentation for Static Camera."""

import argparse
import copy
import random
import sys
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import ultralytics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH     = PROJECT_ROOT / "src"
if SRC_PATH.exists() and str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import mon


data_dir = mon.Path("/root/yolo_datasets")


def _list_subdirs(path: mon.Path) -> list[mon.Path]:
    if hasattr(path, "subdirs"):
        return list(path.subdirs())
    return [p for p in path.iterdir() if p.is_dir()]


def _search_dir_with_keyword(parent: mon.Path, keyword: str, max_depth: int = 2) -> mon.Path | None:
    keyword = keyword.lower()
    queue   = deque([(parent, 0)])
    visited = set()
    while queue:
        path, depth = queue.popleft()
        if path in visited:
            continue
        visited.add(path)
        if depth > 0 and keyword in path.stem.lower():
            return path
        if depth >= max_depth:
            continue
        for sub in _list_subdirs(path):
            queue.append((sub, depth + 1))
    return None


def _resolve_child_dir(parent: mon.Path, names: tuple[str, ...], keyword: str | None = None) -> mon.Path | None:
    """Return the first existing child directory matching ``names`` or keyword search."""
    for name in names:
        if not name:
            continue
        candidate = parent / name
        if candidate.exists():
            return candidate
    if keyword is not None:
        return _search_dir_with_keyword(parent, keyword)
    return None


def _parse_ratio_arg(value: str | None) -> Any:
    """Parse ``--ratio`` CLI values into formats accepted by the augmenter."""
    if value is None:
        return None

    cleaned = value.strip()
    if cleaned == "":
        return None

    lowered = cleaned.lower()
    if lowered in {"even", "uniform"}:
        return lowered

    if "," in cleaned:
        try:
            return [float(part.strip()) for part in cleaned.split(",") if part.strip()]
        except ValueError:
            mon.error_console.log(f"Invalid ratio list '{value}'. Falling back to default.")
            return None

    try:
        return float(cleaned)
    except ValueError:
        mon.error_console.log(f"Invalid ratio value '{value}'. Falling back to default.")
        return None



# ----- Utils -----
def group_image_and_label(data: str, split: str):
    """Group images and labels by their file names."""
    image_dir = data_dir / data / split / "image"
    label_dir = data_dir / data / split / "label"

    if not image_dir.exists():
        raise FileNotFoundError(f"[image_dir] does not exist: {image_dir}.")
    if not label_dir.exists():
        raise FileNotFoundError(f"[label_dir] does not exist: {label_dir}.")

    image_files = sorted([f for f in list(image_dir.rglob("*")) if f.is_image_file()])
    with mon.create_progress_bar() as pbar:
        for i, image_file in pbar.track(
            sequence    = enumerate(image_files),
            total       = len(image_files),
            description = f"[bright_yellow]Grouping"
        ):
            stem   = image_file.stem
            parts  = stem.split("_")[0:2]  # Exclude the last part (e.g., "_01")
            camera = "_".join(parts)       # Join the remaining parts

            new_image_file = image_dir.parent / camera / "image" / image_file.name
            new_image_file.parent.mkdir(parents=True, exist_ok=True)
            mon.copy_file(image_file, new_image_file)

            label_file     = label_dir / f"{stem}.txt"
            new_label_file = label_dir.parent / camera / "label" / label_file.name
            mon.copy_file(label_file, new_label_file)


def concat_image_and_label(data: str, split: str):
    """Concatenate images and labels into a single directory."""
    parent_dir = data_dir / data / split
    image_dir  = parent_dir / "image"
    label_dir  = parent_dir / "label"
    

    if not parent_dir.exists():
        raise FileNotFoundError(f"[parent_dir] does not exist: {parent_dir}.")

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    
    for subdir in sorted(parent_dir.subdirs()):
        if subdir.stem == "image" or subdir.stem == "label":
            continue
        sub_image_dir = parent_dir / subdir.stem / "image_caps"
        sub_label_dir = parent_dir / subdir.stem / "label_caps"

        if not sub_image_dir.exists():
            mon.error_console.log(f"[sub_image_dir] does not exist: {sub_image_dir}.")
            continue
        if not sub_label_dir.exists():
            mon.error_console.log(f"[sub_label_dir] does not exist: {sub_label_dir}.")
            continue

        image_files = sorted([f for f in list(sub_image_dir.rglob("*")) if f.is_image_file()])
        with mon.create_progress_bar() as pbar:
            for i, image_file in pbar.track(
                sequence    = enumerate(image_files),
                total       = len(image_files),
                description = f"[bright_yellow]Concatenating"
            ):
                new_image_file = image_dir / f"{image_file.stem}.jpg"
                new_image_file.parent.mkdir(parents=True, exist_ok=True)
                mon.copy_file(image_file, new_image_file)

                label_file     = sub_label_dir / f"{image_file.stem}.txt"
                new_label_file = label_dir / f"{image_file.stem}.txt"
                new_label_file.parent.mkdir(parents=True, exist_ok=True)
                mon.copy_file(label_file, new_label_file)


# ----- Augmentation -----
class Label:
    """Candidate object for ``CAPS``.

    Args:
        bbox: Bounding box in XYXY format.
        mask: Instance segmentation mask for the object.
        image_path: Path to the image file containing the object.
    """

    def __init__(self, bbox: np.ndarray, mask: np.ndarray, image_path: mon.Path):
        if len(bbox) < 5:
            raise ValueError(f"[bbox] must have at least 5 elements, got {len(bbox)}.")

        self.bbox       = bbox
        self.mask       = mask
        self.image_path = image_path
        self.class_id   = int(bbox[4])
        self.used       = 0


# noinspection PyMethodMayBeStatic
class CutAndPasteStaticAugmentation:
    """CAPS: Cut-And-Paste Augmentation for Static/Surveillance Camera.

    Attributes:
        _suffix: Suffix for the new image and label names.

    Args:
        image_dir: Directory containing the images.
        label_dir: Directory containing the YOLO-format labels.
        num_classes: Number of classes in the dataset.
        sam_model: Path to the SAM model file for auto-annotation (Ultralytics).
        ratio: Ratio of objects to sample per class. Default is ``None``, which
            means all objects will be sampled.
        iou_thres: IoU threshold for filtering candidate labels. Default is 0.0.
        max_tries: Maximum number of tries to find a valid candidate. Default is 10.
        style_transfer: Whether to apply style transfer to the pasted objects.
            Default is ``False``.
        device: Device to run the SAM model on. Default is ``torch.device("cuda")``.
        verbose: Verbosity mode. Default is ``True``.
    """

    _suffix = "caps"  # Suffix for the new image and label files

    def __init__(
        self,
        image_dir     : mon.Path,
        label_dir     : mon.Path,
        num_classes   : int,
        sam_model     : str          = "sam2.1_l.pt",
        ratio         : Any          = None,
        iou_thres     : float        = 0.0,
        max_tries     : int          = 10,
        style_transfer: bool         = False,
        device        : torch.device | str | None = None,
        verbose       : bool         = True,
        min_samples_per_class: int   = 1,
        avoid_same_source   : bool   = True
    ):
        if not image_dir.exists():
            raise FileNotFoundError(f"[image_dir] does not exist: {image_dir}.")
        if not label_dir.exists():
            raise FileNotFoundError(f"[label_dir] does not exist: {label_dir}.")

        mon.console.rule(f"[bold red]{image_dir.parent.stem}")

        # Assign attributes
        self._image_dir     = image_dir
        self._label_dir     = label_dir
        self.new_image_dir  = image_dir.parent / f"{image_dir.stem}_{self._suffix}"
        self.new_label_dir  = label_dir.parent / f"{label_dir.stem}_{self._suffix}"
        self._num_classes   = num_classes
        self.sam_model      = sam_model
        self.iou_thres      = iou_thres
        self.max_tries      = max_tries
        self.style_transfer = style_transfer
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Using device: {device}")
        elif isinstance(device, str):
            device = torch.device(device)
        self.device         = device
        self.verbose        = verbose
        self._run           = 0  # Number of times this augmentation has been run (for naming output files)
        self.min_samples_per_class = max(0, int(min_samples_per_class))
        self.avoid_same_source     = avoid_same_source

        # Initialize attributes
        labels, candidates = self._load_data()
        self._all_labels   = copy.deepcopy(labels)
        self._labels       = copy.deepcopy(labels)
        self._candidates   = self._group_obj_per_class(candidates)
        self._counts       = self._count_obj_per_class(self.all_labels)
        self.ratio         = ratio

        if self.verbose:
            mon.console.log(f"Subdir              : {image_dir.parent.stem}")
            mon.console.log(f"Number of objects   : {len(self.labels)}")
            mon.console.log(f"Number of candidates: {len(candidates)}")
            for k, v in self.candidates.items():
                mon.console.log(f"  |_ Class {k}: {len(v):<10}")

    # ----- Properties -----
    @property
    def sam_model(self) -> ultralytics.SAM:
        """Return the SAM model."""
        return self._sam_model

    @sam_model.setter
    def sam_model(self, model: Any):
        """Set the SAM model."""
        if isinstance(model, str | mon.Path):
            self._sam_model = ultralytics.SAM(model)
        elif isinstance(model, ultralytics.SAM):
            self._sam_model = model
        else:
            raise TypeError(f"[sam_model] must be a string or an instance of ultralytics.SAM, got {type(model)}.")

    @property
    def ratio(self) -> dict[int, float]:
        """Return the ratio of objects to sample per class."""
        return self._ratio

    @ratio.setter
    def ratio(self, ratio: Any):
        """Set the ratio of objects to sample per class."""
        if ratio is None:
            ratio = [1.0] * self._num_classes
        elif isinstance(ratio, int | float):
            ratio = [ratio] * self._num_classes
        elif ratio in ["even", "uniform"]:
            ratio = [1.0 / self._num_classes] * self._num_classes

        if len(ratio) != self._num_classes:
            raise ValueError(f"[ratio] must have the same length as the number of classes, got {len(ratio)} != {self._num_classes}.")
        self._ratio = {k: ratio[int(k)] for k, v in self.counts.items()}

    @property
    def ratio_per_class(self) -> dict[int, float]:
        """Calculate the percentage of each class."""
        counts      = self.counts
        total_count = sum(counts.values())
        ratios      = {k: float(v / total_count) for k, v in counts.items()}
        return ratios

    @property
    def num_samples_per_class(self) -> dict[int, int]:
        """Calculate the number of objects to sample per class."""
        ratio         = self.ratio
        curr_ratio    = self.ratio_per_class
        sample_ratios = {k: float(ratio[k] - curr_ratio[k]) for k, _ in ratio.items()}
        num_samples   = {}
        for k, v in sample_ratios.items():
            candidate_count = len(self.candidates.get(k, []))
            if candidate_count == 0:
                num_samples[k] = 0
                continue

            if v > 0:
                desired = int(v * candidate_count)
                desired = max(desired, self.min_samples_per_class)
            else:
                desired = self.min_samples_per_class if self.min_samples_per_class > 0 else 0

            num_samples[k] = min(desired, candidate_count)
        return num_samples

    @property
    def all_labels(self) -> list[Label]:
        """Return all labels."""
        return self._all_labels

    @property
    def labels(self) -> list[Label]:
        """Return the labels for the current run."""
        return self._labels

    @property
    def candidates(self) -> dict[int, list[Label]]:
        """Return the candidates grouped by class."""
        return self._candidates

    @property
    def counts(self) -> dict[int, int]:
        """Return the counts of objects per class."""
        return self._counts

    # ----- Initialize -----
    def _load_data(self) -> tuple[list[Label], list[Label]]:
        """Load all labels from the label directory."""
        labels      = []
        candidates  = []
        image_files = sorted([f for f in list(self._image_dir.rglob("*")) if f.is_image_file()])
        with mon.create_progress_bar() as pbar:
            for i, image_file in pbar.track(
                sequence    = enumerate(image_files),
                total       = len(image_files),
                description = f"[bright_yellow]Loading"
            ):
                # Read image
                image = cv2.imread(str(image_file))
                h, w, = mon.image_size(image)

                # Read YOLO label file
                label_file = self._label_dir / f"{image_file.stem}.txt"
                if not label_file.is_txt_file(exist=True):
                    continue

                bs = mon.load_hbb(path=label_file, fmt=mon.BBoxFormat.CXCYWHN2XYXY, imgsz=(h, w))
                for b in bs:
                    labels.append(Label(b, None, image_file))

                # Determine candidates objects
                filtered_bs = mon.hbb_filter_iou(bs, iou_thres=self.iou_thres)
                masks       = self._generate_instance_masks(image, filtered_bs)
                for b, m in zip(filtered_bs, masks):
                    if m is None:  # Skip if no mask is found
                        continue
                    candidates.append(Label(b, m, image_file))

        return labels, candidates

    def _generate_instance_masks(self, image: np.ndarray, bbox: np.ndarray) -> list[np.ndarray]:
        sam_results = self.sam_model(image, bboxes=bbox[:, 0:4], device=self.device, verbose=False)
        sam_results = sam_results[0]

        semantic_mask = np.zeros(image.shape, dtype=np.uint8)
        if sam_results.masks is not None:
            for m in sam_results.masks.xy:
                semantic_mask = cv2.fillPoly(semantic_mask, [np.array(m, dtype=np.int32)], (1, 1, 1))

        # Dilate the mask to ensure it covers the object
        # kernel        = np.ones((3, 3), np.uint8)
        # semantic_mask = cv2.dilate(semantic_mask, kernel, iterations=1)

        masks = []
        for b in bbox:
            x1, y1, x2, y2 = b[0:4].astype(int)
            area  = (x2 - x1) * (y2 - y1)
            m     = semantic_mask[y1:y2, x1:x2]
            count = np.count_nonzero(m) / 3.0  # Count non-zero pixels in a single channel
            if count < float(area * 0.6):      # Skip if the mask is too small
                masks.append(None)
            else:
                masks.append(m)

        return masks

    # ----- Sampling -----
    def process(self):
        # Copy and paste objects from candidate to each image
        image_files = sorted([f for f in list(self._image_dir.rglob("*")) if f.is_image_file()])
        with mon.create_progress_bar() as pbar:
            for i, image_file in pbar.track(
                sequence    = enumerate(image_files),
                total       = len(image_files),
                description = f"[bright_yellow]Processing"
            ):
                labels, new_labels = self._get_new_samples(image_file)
                if len(new_labels) == 0:
                    continue
                # Update
                self.all_labels.extend(new_labels)
                self._counts = self._count_obj_per_class(self.all_labels)

                # Copy and paste objects to the image
                image = cv2.imread(str(image_file))
                h, w  = mon.image_size(image)
                image = self._copy_and_paste_labels(image, new_labels)

                new_image_file = self.new_image_dir / f"{image_file.stem}_{self._suffix}_{self._run}.jpg"
                new_image_file.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(new_image_file), image)
                print(f"Saved new image: {new_image_file}")

                # Save new label file
                bs = [l.bbox for l in labels]
                bs = mon.convert_hbb(bs, fmt=mon.BBoxFormat.XYXY2CXCYWHN, imgsz=(h, w))
                new_label_file = self.new_label_dir / f"{image_file.stem}_{self._suffix}_{self._run}.txt"
                new_label_file.parent.mkdir(parents=True, exist_ok=True)
                with open(new_label_file, "w") as f:
                    for b in bs:
                        f.write(f"{int(b[4])} {b[0]:.32f} {b[1]:.32f} {b[2]:.32f} {b[3]:.32f}\n")
                

        self._run += 1

    def _get_new_samples(self, image_file: mon.Path) -> tuple[list[Label], list[Label]]:
        """Get new samples for the given image file."""
        # Get all Labels for this image
        labels     = [l for l in self.labels if l.image_path == image_file]
        new_labels = []

        # Determine number of samples to paste
        samples_per_class = self.num_samples_per_class
        # if self.verbose:
            # mon.console.log(f"Objects per class: {self.counts} | Samples per class: {samples_per_class}")

        samples_per_class = dict(sorted(samples_per_class.items(), key=lambda item: item[1], reverse=True))
        for class_id, num_sample in samples_per_class.items():
            candidates = self.candidates[class_id]
            if self.avoid_same_source:
                candidates = [c for c in candidates if c.image_path != image_file]

            if len(candidates) == 0 or num_sample == 0:
                continue

            # min_used   = min([b.used for b in candidates])
            num_sample = 0
            tries      = 0

            while num_sample < samples_per_class[class_id]:
                # Stop if too many tries (e.g., no more candidates)
                if tries >= self.max_tries:
                    break

                # Randomly select a candidate
                choice    = random.randint(0, len(candidates) - 1)
                new_label = candidates[choice]

                # Skip if the sample has been used too many times
                # if new_label.used > min_used:
                #     continue

                # Determine if the sample can be pasted
                bs  = [l.bbox for l in labels]
                iou = mon.hbb_iou(new_label.bbox, bs)
                if np.any(iou > self.iou_thres):
                    tries += 1
                    continue

                # Add the sample to the image
                labels.append(new_label)
                new_labels.append(new_label)
                num_sample += 1
                candidates[choice].used += 1

                # Reset tries after a successful paste
                tries = 0

        return labels, new_labels

    def _copy_and_paste_labels(self, image: np.ndarray, new_labels: list[Label]) -> np.ndarray:
        # Group labels by image_file
        grouped_labels = {}
        for l in new_labels:
            if l.image_path not in grouped_labels:
                grouped_labels[l.image_path] = [l]
            else:
                grouped_labels[l.image_path].append(l)

        # Copy and paste each label from the source image to the target image
        dst = image.copy()
        for image_file, labels in grouped_labels.items():
            source = cv2.imread(str(image_file))
            if self.style_transfer:
                source = mon.color_transfer(source=source, target=image)
            for l in labels:
                dst = self._copy_and_paste_single_label(src=source, dst=dst, label=l)

        return dst

    def _copy_and_paste_single_label(self, src: np.ndarray, dst: np.ndarray, label: Label) -> np.ndarray:
        """Copy and paste a single ``label`` from ``src`` to ``dst`` image."""
        x1, y1, x2, y2    = label.bbox[:4].astype(int)
        mask              = label.mask
        roi_src           = src[y1:y2, x1:x2]
        roi_dst           = dst[y1:y2, x1:x2]
        dst[y1:y2, x1:x2] = roi_src * mask + roi_dst * (1.0 - mask)
        return dst

    # ----- Utils -----
    def _group_obj_per_class(self, data: list[Label]) -> dict[int, list[Label]]:
        """Group objects per class."""
        groups = {c: [] for c in range(self._num_classes)}
        for b in data:
            c = b.class_id
            if c not in groups:
                groups[c] = []
            groups[c].append(b)
        return groups

    def _count_obj_per_class(self, data: list[Label]) -> dict[int, int]:
        """Count objects per class."""
        counts = {c: 0 for c in range(self._num_classes)}
        for b in data:
            c = b.class_id
            if c not in counts:
                counts[c] = 0
            counts[c] += 1
        return counts

    def _count_obj_per_image(self, data: list[Label], image_file: mon.Path) -> dict[int, int]:
        """Count objects per image."""
        counts = {}
        bs = [b.bbox for b in data if b.image_path == image_file]
        for b in bs:
            c = int(b[4])
            if c not in counts:
                counts[c] = 0
            counts[c] += 1
        return counts


# ----- Convert -----
def convert_all(
    data                  : str,
    split                 : str,
    runs                  : int = 1,
    num_classes           : int = 5,
    sam_model             : str = "sam2.1_l.pt",
    ratio                 : Any = 1,
    iou_thres             : float = 0.00001,
    max_tries             : int = 100,
    style_transfer        : bool = False,
    device                : str | torch.device | None = None,
    min_samples_per_class : int = 1,
    avoid_same_source     : bool = True,
):
    data_root  = data_dir / data / split
    processed  = False
    skip_names = {"image", "label", "images", "labels"}
    for subdir in sorted(data_root.subdirs()):
        if subdir.stem.lower() in skip_names:
            continue

        image_dir = _resolve_child_dir(subdir, ("image", "images"), keyword="image")
        label_dir = _resolve_child_dir(subdir, ("label", "labels"), keyword="label")

        if image_dir is None or label_dir is None:
            mon.error_console.log(f"Skipping {subdir.stem}: missing image or label folder")
            continue

        processed = True

        augment   = CutAndPasteStaticAugmentation(
            image_dir      = image_dir,
            label_dir      = label_dir,
            num_classes    = num_classes,
            sam_model      = sam_model,
            ratio          = ratio,
            iou_thres      = iou_thres,
            max_tries      = max_tries,
            style_transfer = style_transfer,
            device         = device,
            min_samples_per_class = min_samples_per_class,
            avoid_same_source     = avoid_same_source,
        )
        for _ in range(runs):
            augment.process()

    if not processed:
        image_dir = _resolve_child_dir(data_root, ("image", "images"), keyword="image")
        label_dir = _resolve_child_dir(data_root, ("label", "labels"), keyword="label")
        if image_dir is None or label_dir is None:
            mon.error_console.log(f"Skipping {data_root}: missing aggregated image/label folders")
            return

        augment   = CutAndPasteStaticAugmentation(
            image_dir      = image_dir,
            label_dir      = label_dir,
            num_classes    = num_classes,
            sam_model      = sam_model,
            ratio          = ratio,
            iou_thres      = iou_thres,
            max_tries      = max_tries,
            style_transfer = style_transfer,
            device         = device,
            min_samples_per_class = min_samples_per_class,
            avoid_same_source     = avoid_same_source,
        )
        for _ in range(runs):
            augment.process()


def convert_one(
    data                  : str,
    split                 : str,
    subdir                : str | None = None,
    runs                  : int = 1,
    num_classes           : int = 5,
    sam_model             : str = "sam2.1_l.pt",
    ratio                 : Any = 1,
    iou_thres             : float = 0.00001,
    max_tries             : int = 100,
    style_transfer        : bool = False,
    device                : str | torch.device | None = None,
    min_samples_per_class : int = 1,
    avoid_same_source     : bool = True,
):
    base_dir = data_dir / data / split
    if subdir is not None:
        target = base_dir / subdir
        image_dir = _resolve_child_dir(target, ("image", "images"), keyword="image")
        label_dir = _resolve_child_dir(target, ("label", "labels"), keyword="label")
    else:
        image_dir = _resolve_child_dir(base_dir, ("image", "images"), keyword="image")
        label_dir = _resolve_child_dir(base_dir, ("label", "labels"), keyword="label")

    if image_dir is None or label_dir is None:
        raise FileNotFoundError(f"Cannot locate image/label directories under {base_dir if subdir is None else target}")

    augment   = CutAndPasteStaticAugmentation(
        image_dir      = image_dir,
        label_dir      = label_dir,
        num_classes    = num_classes,
        sam_model      = sam_model,
        ratio          = ratio,
        iou_thres      = iou_thres,
        max_tries      = max_tries,
        style_transfer = style_transfer,
        device         = device,
        min_samples_per_class = min_samples_per_class,
        avoid_same_source     = avoid_same_source,
    )
    for _ in range(runs):
        augment.process()


# ----- Main -----
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CAPS augmentation utilities")
    parser.add_argument("--mode", type=str, default="concat", choices=["group","concat","convert_all","convert_one","run_convert_one"],
                        help="Which action to run")
    parser.add_argument("--data", type=str, default="main_dataset", help="Dataset folder name under data_dir")
    parser.add_argument("--split", type=str, default="split", help="Split name (e.g., train/val/test or 'split')")
    parser.add_argument("--subdir", type=str, default=None, help="Subdir for convert_one")
    parser.add_argument("--runs", type=int, default=1, help="Number of runs for conversion")
    parser.add_argument("--num_classes", type=int, default=5, help="Number of classes")
    parser.add_argument("--sam_model", type=str, default="sam2.1_l.pt", help="Path to SAM model")
    parser.add_argument("--device", type=str, default=None, help="Torch device override (e.g., 'cpu' or 'cuda:0')")
    parser.add_argument("--ratio", type=str, default="1.0", help="Sampling ratio per class (float, comma-separated list, or 'even')")
    parser.add_argument("--iouthres", type=float, default=1e-5, help="IoU threshold")
    parser.add_argument("--max_tries", type=int, default=100, help="max tries")
    parser.add_argument("--style_transfer", action="store_true", help="Enable style transfer")
    parser.add_argument("--min_samples_per_class", type=int, default=1, help="Minimum samples to paste per class and image")
    parser.add_argument("--allow_same_source", action="store_true", help="Allow sampling objects from the same source image")
    args = parser.parse_args()

    # ensure data_dir is mon.Path
    if not isinstance(data_dir, mon.Path):
        data_dir = mon.Path(data_dir)

    ratio = _parse_ratio_arg(args.ratio)
    avoid_same_source = not args.allow_same_source

    if args.mode == "group":
        group_image_and_label(args.data, args.split)
    elif args.mode == "concat":
        concat_image_and_label(args.data, args.split)
    elif args.mode == "convert_all":
        convert_all(
            data                  = args.data,
            split                 = args.split,
            runs                  = args.runs,
            num_classes           = args.num_classes,
            sam_model             = args.sam_model,
            device                = args.device,
            ratio                 = ratio,
            iou_thres             = args.iouthres,
            max_tries             = args.max_tries,
            style_transfer        = args.style_transfer,
            min_samples_per_class = args.min_samples_per_class,
            avoid_same_source     = avoid_same_source,
        )
    elif args.mode == "convert_one":
        if args.subdir is None:
            raise ValueError("Please provide --subdir for convert_one")
        convert_one(
            data                  = args.data,
            split                 = args.split,
            subdir                = args.subdir,
            runs                  = args.runs,
            num_classes           = args.num_classes,
            sam_model             = args.sam_model,
            device                = args.device,
            ratio                 = ratio,
            iou_thres             = args.iouthres,
            max_tries             = args.max_tries,
            style_transfer        = args.style_transfer,
            min_samples_per_class = args.min_samples_per_class,
            avoid_same_source     = avoid_same_source,
        )
