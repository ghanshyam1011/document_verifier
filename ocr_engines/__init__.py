# Multi-engine OCR: PaddleOCR, Tesseract, TrOCR, voting

from .paddle_engine import run_paddleocr
from .tesseract_engine import run_tesseract_passes_aadhaar, run_tesseract_passes_pan
from .trocr_engine import run_trocr_bands, run_trocr_with_confidence
from .voting import collect_all_dobs, vote_dob_digit_by_digit, majority_vote_string, correct_name

__all__ = [
    "run_paddleocr",
    "run_tesseract_passes_aadhaar",
    "run_tesseract_passes_pan",
    "run_trocr_bands",
    "run_trocr_with_confidence",
    "collect_all_dobs",
    "vote_dob_digit_by_digit",
    "majority_vote_string",
    "correct_name",
]
