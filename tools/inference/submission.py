#!/usr/bin/env python3
"""
Compact submission.py — inline config, model-only inference.
Edit the CONFIG section below, then run: python submission.py
"""
import sys
import os, json
from pathlib import Path
import argparse
import io
import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
from torch import nn
from tqdm import tqdm
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from engine.core import YAMLConfig
from tools.inference.calc_sim import average_rgb_from_rgba, rgb_to_lab
from tools.inference.remove_bg import mask_image, remove_background
from rembg import remove


# ----------------- DEFAULT CONFIG (override via CLI) -----------------
DEFAULT_DATASET_DIR = "data/"
DEFAULT_CONFIG_PATH = "configs/deimv2/deimv2_dinov3_s_coco.yml"
DEFAULT_CHECKPOINT_PATH = "outputs/deimv2_dinov3_s_coco/best_stg1.pth"
DEFAULT_DEVICE = "cuda"
DEFAULT_OUTPUT_JSON = "result/submission.json"
DEFAULT_SCORE_THR = 0.45
DEFAULT_IMAGE_SIZE = 960  # falls back to cfg.yaml_cfg["eval_spatial_size"] when None
DEFAULT_BATCH_SIZE = 20
DEFAULT_PROGRESS_LEAVE = False
DEFAULT_SIMILARITY_THRESHOLD = 15.0
# --------------------------------------------------------------------

# require YAMLConfig available on PYTHONPATH (same as your project)
# try:
#     from engine.core import YAMLConfig
# except Exception as e:
#     raise RuntimeError("engine.core.YAMLConfig not found on PYTHONPATH") from e

# Minimal model wrapper matching your example
class ModelWrapper(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = cfg.model.deploy()
        self.postprocessor = cfg.postprocessor.deploy()

    def forward(self, images, orig_target_sizes):
        outputs = self.model(images)
        outputs = self.postprocessor(outputs, orig_target_sizes)
        return outputs


def ensure_batch_list(x):
    if isinstance(x, torch.Tensor):
        if x.dim() <= 2:
            return [x]
        return [item for item in x]
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def to_tensor(data, device, dtype=torch.float32):
    if isinstance(data, torch.Tensor):
        return data.to(device=device, dtype=dtype)
    return torch.as_tensor(data, device=device, dtype=dtype)


def prepare_transform(cfg, image_size=None):
    target_size = image_size or cfg.yaml_cfg.get("eval_spatial_size", (960, 960))
    if isinstance(target_size, int):
        target_size = (target_size, target_size)
    norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) if cfg.yaml_cfg.get('DINOv3STAs', False) else T.Lambda(lambda x: x)
    return T.Compose([T.Resize(target_size), T.ToTensor(), norm])


def load_model(config_path, checkpoint_path, device):
    cfg = YAMLConfig(config_path, resume=False)
    if 'HGNetv2' in cfg.yaml_cfg:
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    ck = torch.load(checkpoint_path, map_location=device)
    if 'ema' in ck:
        state = ck['ema']['module']
    elif 'model' in ck:
        state = ck['model']
    else:
        state = ck
    cfg.model.load_state_dict(state)
    model = ModelWrapper(cfg).to(device).eval()
    return cfg, model

def clamp_box(box, width, height):
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width - 1, x2))
    y2 = max(0, min(height - 1, y2))
    return int(x1), int(y1), int(x2), int(y2)


def rgba_to_lab(rgba_img):
    if rgba_img.size == 0:
        raise RuntimeError("Empty RGBA input for LAB conversion")
    avg_rgb, coverage = average_rgb_from_rgba(rgba_img)
    if coverage == 0:
        raise RuntimeError("Alpha mask removed entire crop")
    return rgb_to_lab(avg_rgb)


def remove_bg_and_get_lab(pil_image, bgr_image):
    masks, outputs = mask_image(pil_image)
    rgba = remove_background(masks, bgr_image, outputs)
    return rgba_to_lab(rgba)


def rembg_to_lab(pil_image):
    removed = remove(pil_image)
    if isinstance(removed, bytes):
        pil_rgba = Image.open(io.BytesIO(removed)).convert("RGBA")
    elif isinstance(removed, Image.Image):
        pil_rgba = removed.convert("RGBA")
    else:
        arr = np.asarray(removed)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[2] == 3:
            alpha = np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=arr.dtype)
            arr = np.concatenate([arr, alpha], axis=2)
        pil_rgba = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    return rgba_to_lab(np.array(pil_rgba))


def preprocess_reference_images(ref_dir):
    labs = []
    for path in sorted(ref_dir.iterdir()):
        if not path.is_file():
            continue
        try:
            pil_img = Image.open(path).convert("RGB")
        except Exception:
            continue
        try:
            lab = rembg_to_lab(pil_img)
        except Exception:
            continue
        labs.append(lab)
    if not labs:
        raise RuntimeError(f"No usable reference images in {ref_dir}")
    return np.stack(labs, axis=0)


def crop_and_get_lab(frame_bgr, box):
    x1, y1, x2, y2 = box
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        raise RuntimeError("Zero-sized crop for detection")
    pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    return remove_bg_and_get_lab(pil_crop, crop)


def deltaE2000_batch(lab1, lab2_array):
    if lab2_array is None or lab2_array.size == 0:
        raise RuntimeError("Reference LAB array is empty")
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2_array, dtype=np.float64)
    if lab2.ndim != 2 or lab2.shape[1] != 3:
        raise ValueError("lab2_array must have shape (N,3)")

    L1, a1, b1 = lab1
    L2 = lab2[:, 0]
    a2 = lab2[:, 1]
    b2 = lab2[:, 2]

    avg_L = (L1 + L2) / 2.0
    C1 = np.sqrt(a1**2 + b1**2)
    C2 = np.sqrt(a2**2 + b2**2)
    avg_C = (C1 + C2) / 2.0
    eps = 1e-12
    G = 0.5 * (1 - np.sqrt((avg_C**7) / (avg_C**7 + 25**7 + eps)))

    a1p = (1 + G) * a1
    a2p = (1 + G) * a2

    C1p = np.sqrt(a1p**2 + b1**2)
    C2p = np.sqrt(a2p**2 + b2**2)
    avg_Cp = (C1p + C2p) / 2.0

    h1p_scalar = (np.degrees(np.arctan2(b1, a1p)) % 360)
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    h1p = np.full_like(h2p, h1p_scalar)

    deltahp = h2p - h1p
    deltahp[deltahp > 180] -= 360
    deltahp[deltahp < -180] += 360

    deltaHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(deltahp / 2.0))
    deltaLp = L2 - L1
    deltaCp = C2p - C1p

    avg_hp = (h1p + h2p) / 2.0
    mask = np.abs(h1p - h2p) > 180
    avg_hp[mask] += 180
    avg_hp %= 360

    T = (
        1
        - 0.17 * np.cos(np.radians(avg_hp - 30))
        + 0.24 * np.cos(np.radians(2 * avg_hp))
        + 0.32 * np.cos(np.radians(3 * avg_hp + 6))
        - 0.20 * np.cos(np.radians(4 * avg_hp - 63))
    )

    SL = 1 + (0.015 * (avg_L - 50)**2) / np.sqrt(20 + (avg_L - 50)**2 + eps)
    SC = 1 + 0.045 * avg_Cp
    SH = 1 + 0.015 * avg_Cp * T

    delta_theta = 30 * np.exp(-((avg_hp - 275) / 25)**2)
    RC = 2 * np.sqrt((avg_Cp**7) / (avg_Cp**7 + 25**7 + eps))
    RT = -RC * np.sin(np.radians(2 * delta_theta))

    deltaE = np.sqrt(
        (deltaLp / SL)**2
        + (deltaCp / SC)**2
        + (deltaHp / SH)**2
        + RT * (deltaCp / SC) * (deltaHp / SH)
    )
    return deltaE


def best_similarity(det_lab, ref_labs):
    distances = deltaE2000_batch(det_lab, ref_labs)
    return float(np.min(distances))


def group_intervals(per_frame_boxes, max_gap=1):
    if not per_frame_boxes:
        return []
    intervals = []
    current = []
    last_frame = None
    for item in per_frame_boxes:
        frame = item["frame"]
        if last_frame is None or frame - last_frame <= max_gap:
            current.append(item)
        else:
            intervals.append({"bboxes": current})
            current = [item]
        last_frame = frame
    if current:
        intervals.append({"bboxes": current})
    return intervals


def infer_video(
    model,
    device,
    transform,
    video_path,
    ref_labs,
    score_thr,
    similarity_thr,
    batch_size,
    max_gap,
    progress_desc=None,
    leave=False,
):
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = total_frames if total_frames > 0 else None
    frame_bar = tqdm(total=total_frames, desc=progress_desc, unit="frame", leave=leave) if progress_desc else None

    frame_idx = 0
    per_frame_boxes = []

    try:
        while True:
            frames = []
            metas = []
            raw_bgr_frames = []
            for _ in range(batch_size):
                ret, frame_bgr = cap.read()
                if not ret:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(frame_rgb)
                w, h = pil.size
                frames.append(transform(pil))
                metas.append({"frame": frame_idx, "w": w, "h": h})
                raw_bgr_frames.append(frame_bgr.copy())
                frame_idx += 1
            if not frames:
                break

            batch_tensor = torch.stack(frames).to(device, non_blocking=True)
            orig_sizes = torch.tensor([[m["w"], m["h"]] for m in metas], device=device, dtype=torch.float32)

            with torch.no_grad():
                outputs = model(batch_tensor, orig_sizes)
                labels, boxes, scores = outputs

            boxes_batch = ensure_batch_list(boxes)
            scores_batch = ensure_batch_list(scores)

            if len(boxes_batch) != len(metas) and len(boxes_batch) == 1:
                first = boxes_batch[0]
                if isinstance(first, torch.Tensor) and first.dim() >= 2 and first.shape[0] == len(metas):
                    boxes_batch = [item for item in first]
                elif isinstance(first, (list, tuple)) and len(first) == len(metas):
                    boxes_batch = list(first)
            if len(scores_batch) != len(metas) and len(scores_batch) == 1:
                first = scores_batch[0]
                if isinstance(first, torch.Tensor) and first.dim() >= 1 and first.shape[0] == len(metas):
                    scores_batch = [item for item in first]
                elif isinstance(first, (list, tuple)) and len(first) == len(metas):
                    scores_batch = list(first)

            for meta, boxes_i, scores_i, frame_bgr in zip(metas, boxes_batch, scores_batch, raw_bgr_frames):
                try:
                    boxes_tensor = to_tensor(boxes_i, device=device)
                    scores_tensor = to_tensor(scores_i, device=device, dtype=torch.float32)
                    if boxes_tensor.numel() == 0 or scores_tensor.numel() == 0:
                        continue
                    if boxes_tensor.dim() < 2:
                        boxes_tensor = boxes_tensor.unsqueeze(0)
                    elif boxes_tensor.dim() > 2:
                        boxes_tensor = boxes_tensor.reshape(-1, boxes_tensor.shape[-1])
                    if scores_tensor.dim() > 1:
                        scores_tensor = scores_tensor.reshape(-1)

                    mask = scores_tensor > score_thr
                    if mask.any():
                        masked_scores = scores_tensor[mask]
                        masked_boxes = boxes_tensor[mask]
                        best_idx = torch.argmax(masked_scores)
                        best_box = masked_boxes[best_idx].detach().cpu().tolist()
                        x1, y1, x2, y2 = clamp_box(best_box, meta["w"], meta["h"])
                        if x2 <= x1 or y2 <= y1:
                            continue
                        try:
                            det_lab = crop_and_get_lab(frame_bgr, (x1, y1, x2, y2))
                        except Exception:
                            continue
                        try:
                            best_sim = best_similarity(det_lab, ref_labs)
                        except Exception:
                            continue
                        if best_sim > similarity_thr:
                            continue
                        per_frame_boxes.append({
                            "frame": meta["frame"],
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2
                        })
                except Exception:
                    # unexpected output format: skip frame
                    continue

            if frame_bar:
                frame_bar.update(len(metas))
    finally:
        cap.release()
        if frame_bar:
            frame_bar.close()

    return group_intervals(per_frame_boxes, max_gap=max_gap)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate submission JSON for DEIMv2 drone search task")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_DIR, help="Path to dataset directory containing samples/")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to model YAML config")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT_PATH, help="Path to trained checkpoint (.pth)")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Device string, e.g. cuda or cpu")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_JSON, help="Output JSON filename")
    parser.add_argument("--score-thr", type=float, default=DEFAULT_SCORE_THR, help="Confidence threshold for detections")
    parser.add_argument("--similarity-thr", type=float, default=DEFAULT_SIMILARITY_THRESHOLD, help="DeltaE2000 threshold; detections above this value are discarded")
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("W","H"), default=None, help="Resize resolution (defaults to config eval_spatial_size)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Number of frames per inference batch")
    parser.add_argument("--max-gap", type=int, default=1, help="Frames gap to separate detection intervals")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True, help="Display per-video tqdm progress bar")
    parser.add_argument("--leave-progress", action="store_true", default=DEFAULT_PROGRESS_LEAVE, help="Keep tqdm bars after each video completes")
    return parser.parse_args()


def main():
    args = parse_args()
    requested_device = args.device
    use_cuda = requested_device.startswith("cuda") and torch.cuda.is_available()
    device = torch.device(requested_device if use_cuda else "cpu")
    if requested_device.startswith("cuda") and not use_cuda:
        print("[warning] CUDA requested but not available. Falling back to CPU.")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except AttributeError:
            pass

    cfg, model = load_model(args.config, args.checkpoint, device)
    transform = prepare_transform(cfg, tuple(args.image_size) if args.image_size else None)

    samples_dir = Path(args.dataset) / "samples"
    if not samples_dir.exists():
        raise RuntimeError(f"samples/ not found under {args.dataset}")

    submission = []
    sample_dirs = sorted(p for p in samples_dir.iterdir() if p.is_dir())
    total_samples = len(sample_dirs)
    for idx, sample in enumerate(sample_dirs, start=1):
        message = f"[{idx}/{total_samples}] Processing {sample.name}"
        if args.progress:
            tqdm.write(message)
        else:
            print(message)
        vidfile = sample / "drone_video.mp4"
        ref_paths = sample / "object_images"
        if not ref_paths.exists():
            print("[ERROR] Cannot find ref_image path")
            continue
        try:
            ref_labs = preprocess_reference_images(ref_paths)
        except RuntimeError as exc:
            print(f"[ERROR] {exc}")
            continue

        if not vidfile.exists():
            submission.append({"video_id": sample.name, "detections": []})
            continue
        detections = infer_video(
            model,
            device,
            transform,
            vidfile,
            ref_labs,
            args.score_thr,
            args.similarity_thr,
            args.batch_size,
            args.max_gap,
            progress_desc=sample.name if args.progress else None,
            leave=args.leave_progress,
        )
        submission.append({"video_id": sample.name, "detections": detections})

    with open(args.output, "w") as f:
        json.dump(submission, f, indent=2)
    print(f"Wrote submission -> {args.output}")

if __name__ == "__main__":
    main()
