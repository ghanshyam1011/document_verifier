"""
TrOCR transformer OCR — best for blurry images.
Band-based (8 horizontal slices) and full-image with confidence.
"""

import cv2
import numpy as np


def run_trocr_bands(image_input, num_bands=8, model_name="microsoft/trocr-base-printed", log_callback=None):
    """
    Run TrOCR on horizontal bands. Good for printed ID cards.
    image_input: file path (str) or BGR/gray numpy array.
    Returns (text: str, available: bool).
    """
    def info(msg):
        if log_callback:
            log_callback(msg)

    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        from PIL import Image as PILImage
        import torch
    except ImportError:
        return "", False

    try:
        info("Initializing TrOCR (microsoft/trocr-base-printed)...")
        processor = TrOCRProcessor.from_pretrained(model_name, use_fast=True)
        model = VisionEncoderDecoderModel.from_pretrained(model_name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()

        if isinstance(image_input, str):
            pil_img = PILImage.open(image_input).convert("RGB")
        elif len(image_input.shape) == 2:
            pil_img = PILImage.fromarray(cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB))
        else:
            pil_img = PILImage.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))

        h, w = pil_img.size[1], pil_img.size[0]
        band_h = h // num_bands
        all_lines = []

        with torch.no_grad():
            for i in range(num_bands):
                y1, y2 = i * band_h, min((i + 1) * band_h, h)
                band = pil_img.crop((0, y1, w, y2))
                arr = np.array(band)
                if np.mean(arr) > 245:
                    continue
                pixel_values = processor(images=band, return_tensors="pt").pixel_values.to(device)
                generated_ids = model.generate(pixel_values)
                text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
                if text:
                    all_lines.append(text)

        return "\n".join(all_lines), True

    except Exception as e:
        if log_callback:
            log_callback(f"TrOCR failed: {e}")
        return "", False


def run_trocr_with_confidence(image_input, confidence_threshold=0.5, model_name="microsoft/trocr-large-printed", log_callback=None):
    """
    Full-image TrOCR with per-token confidence. Returns (text, confidence, available).
    """
    def info(msg):
        if log_callback:
            log_callback(msg)

    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        from PIL import Image as PILImage
        import torch
        import torch.nn.functional as F
    except ImportError:
        return "", 0.0, False

    try:
        info("Loading TrOCR model (microsoft/trocr-large-printed)...")
        processor = TrOCRProcessor.from_pretrained(model_name)
        model = VisionEncoderDecoderModel.from_pretrained(model_name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)

        if isinstance(image_input, str):
            pil_img = PILImage.open(image_input).convert("RGB")
        else:
            rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
            pil_img = PILImage.fromarray(rgb)

        pixel_values = processor(pil_img, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            outputs = model.generate(
                pixel_values,
                output_scores=True,
                return_dict_in_generate=True,
                max_new_tokens=128,
            )

        generated_text = processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0].strip()

        if outputs.scores:
            token_confs = []
            for score_tensor in outputs.scores:
                probs = F.softmax(score_tensor, dim=-1)
                token_confs.append(probs.max(dim=-1).values.item())
            mean_conf = sum(token_confs) / len(token_confs) if token_confs else 0.0
        else:
            mean_conf = 1.0

        if mean_conf < confidence_threshold:
            return "", mean_conf, True
        return generated_text, mean_conf, True

    except Exception as e:
        if log_callback:
            log_callback(f"TrOCR failed: {e}")
        return "", 0.0, False
