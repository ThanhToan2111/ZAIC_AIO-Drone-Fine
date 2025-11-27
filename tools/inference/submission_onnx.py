#!/usr/bin/env python3
"""ONNX-based submission script with batch processing."""
import sys
import os
import json
from pathlib import Path
import argparse
import io
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
import torchvision.transforms as T
from tqdm import tqdm
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from engine.core import YAMLConfig
from tools.inference.calc_sim import average_rgb_from_rgba, rgb_to_lab
from tools.inference.remove_bg import mask_image, remove_background
from rembg import remove


# ----------------- DEFAULT CONFIG (override via CLI) -----------------
DEFAULT_DATASET_DIR = "data/"
DEFAULT_CONFIG_PATH = "configs/deimv2/deimv2_dinov3_s_coco.yml"
DEFAULT_ONNX_PATH = "outputs/deimv2_dinov3_s_coco/best_fp16.onnx"
DEFAULT_DEVICE = "cuda"
DEFAULT_OUTPUT_JSON = "result/submission.json"
DEFAULT_SCORE_THR = 0.45
DEFAULT_IMAGE_SIZE = 960  # falls back to cfg.yaml_cfg["eval_spatial_size"] when None
DEFAULT_BATCH_SIZE = 1
DEFAULT_PROGRESS_LEAVE = False
DEFAULT_SIMILARITY_THRESHOLD = 15.0
# --------------------------------------------------------------------

# require YAMLConfig available on PYTHONPATH (same as your project)
# try:
#     from engine.core import YAMLConfig
# except Exception as e:
#     raise RuntimeError("engine.core.YAMLConfig not found on PYTHONPATH") from e

def load_config(config_path):
    cfg = YAMLConfig(config_path, resume=False)
    if 'HGNetv2' in cfg.yaml_cfg:
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    return cfg


def build_onnx_session(onnx_path, device):
    session_options = ort.SessionOptions()
    available = ort.get_available_providers()

    if device.startswith('cuda') and 'CUDAExecutionProvider' in available:
        device_id = 0
        if ':' in device:
            try:
                device_id = int(device.split(':')[1])
            except ValueError:
                device_id = 0
        providers = [
            ('CUDAExecutionProvider', {
                'device_id': device_id,
                'arena_extend_strategy': 'kNextPowerOfTwo',
                'cudnn_conv_algo_search': 'HEURISTIC'
            }),
            'CPUExecutionProvider'
        ]
    else:
        if device.startswith('cuda'):
            print('[warning] CUDAExecutionProvider unavailable. Falling back to CPUExecutionProvider.')
        providers = ['CPUExecutionProvider']

    session = ort.InferenceSession(onnx_path, sess_options=session_options, providers=providers)
    return session


def ensure_batch_list(x):
    if isinstance(x, torch.Tensor):
        if x.dim() <= 2:
            return [x]
        return [item for item in x]
    if isinstance(x, np.ndarray):
        if x.ndim <= 1:
            return [x]
        return [item for item in x]
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def to_tensor(data, dtype=torch.float32):
    if isinstance(data, torch.Tensor):
        return data.to(dtype=dtype)
    if isinstance(data, np.ndarray):
        return torch.from_numpy(data).to(dtype=dtype)
    return torch.as_tensor(data, dtype=dtype)


def prepare_transform(cfg, image_size=None):
    target_size = image_size or cfg.yaml_cfg.get("eval_spatial_size", (960, 960))
    if isinstance(target_size, int):
        target_size = (target_size, target_size)
    norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) if cfg.yaml_cfg.get('DINOv3STAs', False) else T.Lambda(lambda x: x)
    return T.Compose([T.Resize(target_size), T.ToTensor(), norm])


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
    session,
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

            batch_tensor = torch.stack(frames)
            orig_sizes = torch.tensor([[m["w"], m["h"]] for m in metas], dtype=torch.int64)

            chunk_size = len(frames)
            chunk_start = 0
            while chunk_start < len(frames):
                chunk_size = max(1, min(chunk_size, len(frames) - chunk_start))
                chunk_end = chunk_start + chunk_size
                chunk_tensor = batch_tensor[chunk_start:chunk_end]
                chunk_sizes = orig_sizes[chunk_start:chunk_end]
                chunk_metas = metas[chunk_start:chunk_end]
                chunk_bgrs = raw_bgr_frames[chunk_start:chunk_end]

                try:
                    chunk_outputs = session.run(
                        None,
                        {
                            'images': chunk_tensor.numpy(),
                            'orig_target_sizes': chunk_sizes.numpy()
                        },
                    )
                except Exception as exc:
                    message = str(exc)
                    if 'Failed to allocate memory' in message and chunk_size > 1:
                        chunk_size = max(1, chunk_size // 2)
                        print(f"[warning] ONNXRuntime OOM detected, retrying with chunk size {chunk_size}...")
                        continue
                    raise

                labels, boxes, scores = chunk_outputs

                boxes_batch = ensure_batch_list(boxes)
                scores_batch = ensure_batch_list(scores)

                if len(boxes_batch) != len(chunk_metas) and len(boxes_batch) == 1:
                    first = boxes_batch[0]
                    if isinstance(first, torch.Tensor) and first.dim() >= 2 and first.shape[0] == len(chunk_metas):
                        boxes_batch = [item for item in first]
                    elif isinstance(first, (list, tuple)) and len(first) == len(chunk_metas):
                        boxes_batch = list(first)
                if len(scores_batch) != len(chunk_metas) and len(scores_batch) == 1:
                    first = scores_batch[0]
                    if isinstance(first, torch.Tensor) and first.dim() >= 1 and first.shape[0] == len(chunk_metas):
                        scores_batch = [item for item in first]
                    elif isinstance(first, (list, tuple)) and len(first) == len(chunk_metas):
                        scores_batch = list(first)

                for meta, boxes_i, scores_i, frame_bgr in zip(chunk_metas, boxes_batch, scores_batch, chunk_bgrs):
                    try:
                        boxes_tensor = to_tensor(boxes_i)
                        scores_tensor = to_tensor(scores_i, dtype=torch.float32)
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
                        continue

                chunk_start = chunk_end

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
    parser.add_argument("--onnx", default=DEFAULT_ONNX_PATH, help="Path to ONNX model for inference")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Device/provider string, e.g. cuda or cpu")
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
    cfg = load_config(args.config)
    session = build_onnx_session(args.onnx, args.device)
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
            session,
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
