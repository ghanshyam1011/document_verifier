"""
Remove colored header/footer strips (tricolor, blue ITD header) from ID card images.
"""

import cv2
import numpy as np


def remove_color_strips(img, doc_type="aadhaar"):
    """
    Remove colored strips that confuse thresholding.
    doc_type: "aadhaar" (saffron+green), "pan" (blue), "voter" (saffron+blue variants).
    Returns cleaned BGR image.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    if doc_type == "aadhaar":
        m1 = cv2.inRange(hsv, np.array([5, 80, 80]), np.array([25, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([40, 50, 50]), np.array([85, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
    elif doc_type == "pan":
        mask = cv2.inRange(hsv, np.array([95, 60, 40]), np.array([135, 255, 255]))
    elif doc_type == "voter":
        m1 = cv2.inRange(hsv, np.array([5, 80, 80]), np.array([25, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([95, 60, 40]), np.array([135, 255, 255]))
        m3 = cv2.inRange(hsv, np.array([115, 60, 40]), np.array([145, 255, 255]))
        mask = cv2.bitwise_or(cv2.bitwise_or(m1, m2), m3)
    else:
        mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    cleaned = img.copy()
    cleaned[mask > 0] = 255
    return cleaned
