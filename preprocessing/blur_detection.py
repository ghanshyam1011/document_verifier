"""
Blur detection (Laplacian variance) and adaptive sharpening.
Used to improve OCR on blurry ID card images.
"""

import cv2
import numpy as np


def measure_blur(gray):
    """Returns (score, label). Higher score = sharper image."""
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if score > 300:
        label = "SHARP"
    elif score > 100:
        label = "MODERATE BLUR"
    elif score > 30:
        label = "BLURRY"
    else:
        label = "VERY BLURRY"
    return score, label


def unsharp_mask(gray, sigma, strength):
    """
    Unsharp mask: result = orig*(1+s) - blurred*s
    Higher sigma = fixes wider/softer blur.
    Higher strength = more aggressive edge boost.
    """
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(gray, 1 + strength, blurred, -strength, 0)


def wiener_deconvolution(gray, kernel_size=5, snr=0.02):
    """
    Wiener filter in frequency domain.
    Best for motion blur / out-of-focus images.
    """
    img_f = gray.astype(np.float64) / 255.0
    h, w = img_f.shape

    psf = cv2.getGaussianKernel(kernel_size, -1)
    psf = psf @ psf.T
    psf /= psf.sum()

    ph, pw = psf.shape
    psf_pad = np.zeros((h, w), dtype=np.float64)
    psf_pad[:ph, :pw] = psf
    psf_pad = np.roll(np.roll(psf_pad, -ph // 2, axis=0), -pw // 2, axis=1)

    IMG = np.fft.fft2(img_f)
    PSF = np.fft.fft2(psf_pad)
    PSF_c = np.conj(PSF)
    wiener = PSF_c / (PSF * PSF_c + snr)
    result = np.abs(np.fft.ifft2(IMG * wiener))
    return np.clip(result * 255.0, 0, 255).astype(np.uint8)


def laplacian_sharpen(gray):
    """
    Subtracts the Laplacian from the image.
    result = original - Laplacian(original)
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    lap = np.clip(lap, -128, 128).astype(np.int16)
    result = np.clip(gray.astype(np.int16) - lap, 0, 255)
    return result.astype(np.uint8)


def high_pass_blend(gray, sigma=5, blend=0.5):
    """
    high_pass = original - GaussianBlur(original)
    result = original + blend * high_pass
    """
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    high_pass = cv2.subtract(gray, blurred)
    return cv2.addWeighted(gray, 1.0, high_pass, blend, 0)


def adaptive_sharpen(gray, log_callback=None):
    """
    Blur detection + adaptive sharpening pipeline.
    log_callback: optional fn(msg) for info/warn (e.g. print).
    Returns sharpened uint8 image.
    """
    def info(msg):
        if log_callback:
            log_callback(msg)

    score, label = measure_blur(gray)
    info(f"Laplacian variance score : {score:.2f}")
    info(f"Blur level detected      : {label}")

    if score > 300:
        info("Strategy: SHARP — light unsharp mask only")
        result = unsharp_mask(gray, sigma=1.5, strength=0.6)
    elif score > 100:
        info("Strategy: MODERATE — unsharp mask + high-pass")
        result = unsharp_mask(gray, sigma=2.0, strength=1.2)
        result = high_pass_blend(result, sigma=4, blend=0.3)
    elif score > 30:
        info("Strategy: BLURRY — strong unsharp + Laplacian + high-pass")
        result = unsharp_mask(gray, sigma=2.5, strength=1.8)
        result = laplacian_sharpen(result)
        result = high_pass_blend(result, sigma=5, blend=0.5)
    else:
        info("Strategy: VERY BLURRY — Wiener deconv + full pipeline")
        result = wiener_deconvolution(gray, kernel_size=7, snr=0.02)
        result = unsharp_mask(result, sigma=2.0, strength=1.5)
        result = laplacian_sharpen(result)
        result = high_pass_blend(result, sigma=4, blend=0.4)

    after_score, after_label = measure_blur(result)
    info(f"Sharpness before : {score:.2f}  ({label})")
    info(f"Sharpness after  : {after_score:.2f}  ({after_label})")
    gain = ((after_score - score) / max(score, 1)) * 100
    info(f"Sharpness improved by    : {gain:.1f}%")
    return result
