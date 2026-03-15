"""
5-pass (Aadhaar) and 6-pass (PAN) Tesseract multi-config OCR.
"""

import cv2
import pytesseract
from PIL import Image


def _run_one(img_input, config, log_callback=None):
    try:
        if hasattr(img_input, 'shape'):
            # numpy array
            if len(img_input.shape) == 2:
                img_pil = Image.fromarray(img_input)
            else:
                img_pil = Image.fromarray(cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB))
        else:
            img_pil = img_input
        text = pytesseract.image_to_string(img_pil, config=config).strip()
        return text
    except Exception:
        return ""


def run_tesseract_passes_aadhaar(binary, original_color, log_callback=None):
    """
    5-pass Tesseract for Aadhaar: binary/color/gray, eng, hin+eng, psm 4/6/11.
    Returns list of text strings (one per pass).
    """
    texts = []
    texts.append(_run_one(binary, "--oem 3 --psm 6 -l eng", log_callback))
    texts.append(_run_one(binary, "--oem 3 --psm 4 -l eng", log_callback))
    pil_color = Image.fromarray(cv2.cvtColor(original_color, cv2.COLOR_BGR2RGB))
    texts.append(_run_one(pil_color, "--oem 3 --psm 6 -l eng", log_callback))
    try:
        texts.append(_run_one(binary, "--oem 3 --psm 6 -l hin+eng", log_callback))
    except Exception:
        pass
    gray = cv2.cvtColor(original_color, cv2.COLOR_BGR2GRAY)
    texts.append(_run_one(gray, "--oem 3 --psm 11 -l eng", log_callback))
    return texts


def run_tesseract_passes_pan(binary, original_color, log_callback=None):
    """
    6-pass Tesseract for PAN: includes psm7 (single line) for PAN number.
    Returns list of text strings.
    """
    texts = []
    texts.append(_run_one(binary, "--oem 3 --psm 6 -l eng", log_callback))
    texts.append(_run_one(binary, "--oem 3 --psm 7 -l eng", log_callback))
    pil_color = Image.fromarray(cv2.cvtColor(original_color, cv2.COLOR_BGR2RGB))
    texts.append(_run_one(pil_color, "--oem 3 --psm 6 -l eng", log_callback))
    try:
        texts.append(_run_one(binary, "--oem 3 --psm 6 -l hin+eng", log_callback))
    except Exception:
        pass
    gray = cv2.cvtColor(original_color, cv2.COLOR_BGR2GRAY)
    texts.append(_run_one(gray, "--oem 3 --psm 11 -l eng", log_callback))
    texts.append(_run_one(binary, "--oem 3 --psm 3 -l eng", log_callback))
    return texts
