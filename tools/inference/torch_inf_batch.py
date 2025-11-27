"""
DEIMv2: Real-Time Object Detection Meets DINOv3
Copyright (c) 2025 The DEIMv2 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageDraw

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from engine.core import YAMLConfig
from rembg import remove

from tools.inference.calc_sim import average_rgb_from_rgba, rgb_to_lab
from tools.inference.remove_bg import batch_remove_background

DEFAULT_SCORE_THR = 0.45
DEFAULT_SIMILARITY_THR = 5.0


def ensure_batch_list(x):
    if isinstance(x, torch.Tensor):
        if x.dim() <= 2:
            return [x]
        return [item for item in x]
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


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
    for path in sorted(Path(ref_dir).iterdir()):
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


def batch_crops_to_labs(crops_bgr):
    if not crops_bgr:
        return []
    pil_images = [Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)) for crop in crops_bgr]
    rgba_list = batch_remove_background(pil_images, crops_bgr)
    labs = []
    for rgba in rgba_list:
        try:
            labs.append(rgba_to_lab(rgba))
        except RuntimeError:
            labs.append(None)
    return labs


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


def build_detections(labels, boxes, scores, frame_bgr, ref_labs, score_thr, similarity_thr):
    detections = []
    height, width = frame_bgr.shape[:2]
    scores_tensor = scores.detach().cpu()
    boxes_tensor = boxes.detach().cpu()
    labels_tensor = labels.detach().cpu()

    if scores_tensor.ndim > 1:
        scores_tensor = scores_tensor.reshape(-1)
    if boxes_tensor.ndim > 2:
        boxes_tensor = boxes_tensor.reshape(-1, boxes_tensor.shape[-1])
    if labels_tensor.ndim > 1:
        labels_tensor = labels_tensor.reshape(-1)

    total = min(scores_tensor.shape[0], boxes_tensor.shape[0], labels_tensor.shape[0])
    candidates = []
    for idx in range(total):
        score = float(scores_tensor[idx])
        if score <= score_thr:
            continue
        box = boxes_tensor[idx].tolist()
        x1, y1, x2, y2 = clamp_box(box, width, height)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = None
        if ref_labs is not None:
            crop = frame_bgr[y1:y2, x1:x2].copy()
            if crop.size == 0:
                continue
        candidates.append({
            "label": int(labels_tensor[idx].item()),
            "box": [x1, y1, x2, y2],
            "score": score,
            "crop": crop,
        })

    if not candidates:
        return detections

    if ref_labs is not None:
        crop_labs = batch_crops_to_labs([c["crop"] for c in candidates])
    else:
        crop_labs = [None] * len(candidates)

    for cand, det_lab in zip(candidates, crop_labs):
        similarity = None
        if ref_labs is not None:
            if det_lab is None:
                continue
            similarity = best_similarity(det_lab, ref_labs)
            if similarity > similarity_thr:
                continue
        detections.append({
            "label": cand["label"],
            "box": cand["box"],
            "score": cand["score"],
            "similarity": similarity,
        })
    return detections


def draw_detections(image, detections):
    drawer = ImageDraw.Draw(image)
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        drawer.rectangle([x1, y1, x2, y2], outline="red", width=2)
        text = f"{det['label']} {det['score']:.2f}"
        if det["similarity"] is not None:
            text += f" ΔE:{det['similarity']:.1f}"
        drawer.text((x1, y1), text, fill="blue")


def process_image(model, device, file_path, ref_labs, score_thr, similarity_thr, size=(960, 960), vit_backbone=False):
    im_pil = Image.open(file_path).convert('RGB')
    w, h = im_pil.size
    orig_size = torch.tensor([[w, h]]).to(device)

    transforms = T.Compose([
        T.Resize(size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        if vit_backbone else T.Lambda(lambda x: x)
    ])
    im_data = transforms(im_pil).unsqueeze(0).to(device)

    output = model(im_data, orig_size)
    labels, boxes, scores = output
    labels_batch = ensure_batch_list(labels)
    boxes_batch = ensure_batch_list(boxes)
    scores_batch = ensure_batch_list(scores)

    frame_bgr = cv2.cvtColor(np.array(im_pil), cv2.COLOR_RGB2BGR)
    detections = []
    for lab_tensor, box_tensor, score_tensor in zip(labels_batch, boxes_batch, scores_batch):
        detections.extend(
            build_detections(lab_tensor, box_tensor, score_tensor, frame_bgr, ref_labs, score_thr, similarity_thr)
        )
    draw_detections(im_pil, detections)
    im_pil.save('torch_results.jpg')


def _align_batch_outputs(batch_items, target_len):
    items = ensure_batch_list(batch_items)
    if len(items) == target_len:
        return items
    if len(items) == 1:
        first = items[0]
        if isinstance(first, torch.Tensor) and first.dim() >= 1 and first.shape[0] == target_len:
            return [first[i] for i in range(target_len)]
        if isinstance(first, (list, tuple)) and len(first) == target_len:
            return list(first)
    return items


def process_video(
    model,
    device,
    file_path,
    ref_labs,
    score_thr,
    similarity_thr,
    size=(960, 960),
    vit_backbone=False,
    batch_size=1,
):
    cap = cv2.VideoCapture(file_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('torch_results.mp4', fourcc, fps, (orig_w, orig_h))

    transforms = T.Compose([
        T.Resize(size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        if vit_backbone else T.Lambda(lambda x: x)
    ])

    frame_count = 0
    print("Processing video frames...")
    while True:
        batch_frames = []
        batch_pils = []
        batch_bgr = []
        batch_sizes = []
        for _ in range(batch_size):
            ret, frame = cap.read()
            if not ret:
                break
            frame_bgr = frame.copy()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            w, h = frame_pil.size
            batch_frames.append(transforms(frame_pil))
            batch_pils.append(frame_pil)
            batch_bgr.append(frame_bgr)
            batch_sizes.append((w, h))
        if not batch_frames:
            break

        batch_tensor = torch.stack(batch_frames).to(device)
        orig_sizes = torch.tensor(batch_sizes, device=device, dtype=torch.float32)

        with torch.no_grad():
            labels, boxes, scores = model(batch_tensor, orig_sizes)

        labels_batch = _align_batch_outputs(labels, len(batch_frames))
        boxes_batch = _align_batch_outputs(boxes, len(batch_frames))
        scores_batch = _align_batch_outputs(scores, len(batch_frames))

        for frame_pil, frame_bgr, lab_tensor, box_tensor, score_tensor in zip(
            batch_pils, batch_bgr, labels_batch, boxes_batch, scores_batch
        ):
            detections = build_detections(
                lab_tensor,
                box_tensor,
                score_tensor,
                frame_bgr,
                ref_labs,
                score_thr,
                similarity_thr,
            )
            draw_detections(frame_pil, detections)
            frame_drawn = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
            out.write(frame_drawn)
            frame_count += 1
            if frame_count % 10 == 0:
                print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    print("Video processing complete. Result saved as 'torch_results.mp4'.")


def main(args):
    """Main function"""
    cfg = YAMLConfig(args.config, resume=args.resume)

    if 'HGNetv2' in cfg.yaml_cfg:
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        if 'ema' in checkpoint:
            state = checkpoint['ema']['module']
        else:
            state = checkpoint['model']
    else:
        raise AttributeError('Only support resume to load model.state_dict by now.')

    # Load train mode state and convert to deploy mode
    cfg.model.load_state_dict(state)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    device = args.device
    model = Model().to(device)
    img_size = cfg.yaml_cfg["eval_spatial_size"]
    vit_backbone = cfg.yaml_cfg.get('DINOv3STAs', False)

    ref_labs = None
    if args.ref_dir:
        ref_path = Path(args.ref_dir)
        if not ref_path.exists():
            raise RuntimeError(f"Reference directory not found: {ref_path}")
        ref_labs = preprocess_reference_images(ref_path)

    file_path = args.input
    score_thr = args.score_thr
    similarity_thr = args.similarity_thr

    if os.path.splitext(file_path)[-1].lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
        process_image(
            model,
            device,
            file_path,
            ref_labs,
            score_thr,
            similarity_thr,
            img_size,
            vit_backbone,
        )
        print("Image processing complete.")
    else:
        process_video(
            model,
            device,
            file_path,
            ref_labs,
            score_thr,
            similarity_thr,
            img_size,
            vit_backbone,
            batch_size=args.batch_size,
        )


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('-r', '--resume', type=str, required=True)
    parser.add_argument('-i', '--input', type=str, required=True)
    parser.add_argument('-d', '--device', type=str, default='cpu')
    parser.add_argument('--ref-dir', type=str, help='Directory containing reference object_images for similarity filtering')
    parser.add_argument('--score-thr', type=float, default=DEFAULT_SCORE_THR, help='Confidence threshold for detections')
    parser.add_argument('--similarity-thr', type=float, default=DEFAULT_SIMILARITY_THR, help='DeltaE2000 threshold; detections above this value are filtered out when ref-dir is provided')
    parser.add_argument('--batch-size', type=int, default=4, help='Number of frames to process per forward pass during video inference')
    args = parser.parse_args()
    main(args)
