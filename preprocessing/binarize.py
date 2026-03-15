"""
Otsu + adaptive threshold and morphological cleanup for OCR.
"""

import cv2
import numpy as np


def binarize(gray, block_size=21, C=10):
    """
    Returns (otsu, adaptive, blended) binary images.
    """
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=block_size, C=C
    )
    blended = cv2.bitwise_or(otsu, adaptive)
    return otsu, adaptive, blended


def deskew(binary):
    """Correct small tilt via minAreaRect."""
    coords = np.column_stack(np.where(binary < 127))
    if len(coords) < 10:
        return binary
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90
    if abs(angle) < 0.3:
        return binary
    h, w = binary.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(
        binary, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )


def morph_cleanup(binary):
    """CLOSE (1x1) → OPEN (1x1) → CLOSE (2x1)."""
    k1 = np.ones((1, 1), np.uint8)
    k2 = np.ones((2, 1), np.uint8)
    out = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k1)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k1)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k2)
    return out
