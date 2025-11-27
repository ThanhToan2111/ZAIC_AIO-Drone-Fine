import torch
from transformers import Sam2Processor, Sam2Model
from PIL import Image
import requests
import numpy as np
import cv2
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

local_model_path = "sam2_offline"
if not os.path.exists(local_model_path):
    raise FileNotFoundError(f"Could not find the folder '{local_model_path}'. Make sure you transferred it correctly.")

# model = Sam2Model.from_pretrained("facebook/sam2-hiera-tiny").to(device)
# processor = Sam2Processor.from_pretrained("facebook/sam2-hiera-tiny")
model = Sam2Model.from_pretrained(local_model_path).to(device)
processor = Sam2Processor.from_pretrained(local_model_path)

def mask_image(image):
    inputs = processor(images=image,
                       return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    masks = processor.post_process_masks(outputs.pred_masks.cpu(),
                                         inputs["original_sizes"])[0]
    return masks, outputs

def remove_background(mask, image, output):
    mask_batch = mask.squeeze(0)  # shape: (num_masks, H, W)
    mask_scores = output.iou_scores.squeeze(0).cpu()
    best_mask_idx = int(torch.argmax(mask_scores))
    selected_mask = mask_batch[best_mask_idx].cpu().numpy()
    mask_binary = selected_mask > 0.5

    cropped_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transparent_bg = np.zeros((*mask_binary.shape, 4), dtype=np.uint8)
    transparent_bg[..., :3] = cropped_rgb * mask_binary[..., None]
    transparent_bg[..., 3] = (mask_binary * 255).astype(np.uint8)

    return transparent_bg


def batch_remove_background(pil_images, bgr_images):
    if not pil_images:
        return []
    inputs = processor(images=pil_images, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    masks_batch = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])
    transparent_list = []

    for idx, (masks, bgr_image) in enumerate(zip(masks_batch, bgr_images)):
        mask_array = masks.squeeze(0)
        mask_scores = outputs.iou_scores[idx].squeeze(0).cpu()
        best_mask_idx = int(torch.argmax(mask_scores))
        selected_mask = mask_array[best_mask_idx].cpu().numpy()
        mask_binary = selected_mask > 0.5

        cropped_rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        transparent_bg = np.zeros((*mask_binary.shape, 4), dtype=np.uint8)
        transparent_bg[..., :3] = cropped_rgb * mask_binary[..., None]
        transparent_bg[..., 3] = (mask_binary * 255).astype(np.uint8)
        transparent_list.append(transparent_bg)

    return transparent_list