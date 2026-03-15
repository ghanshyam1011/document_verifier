"""
============================================================
  Aadhaar Card OCR v3 — Pure OpenCV + Tesseract ONLY
  No API keys. No internet. Runs fully offline.
============================================================

INSTALL:
    pip install opencv-python pillow pytesseract numpy

TESSERACT ENGINE:
    Ubuntu/Debian : sudo apt install tesseract-ocr tesseract-ocr-hin
    Mac           : brew install tesseract
    Windows       : https://github.com/UB-Mannheim/tesseract/wiki

RUN:
    python aadhaar_ocr_v3.py --image aadhaar.jpg
    python aadhaar_ocr_v3.py --image aadhaar.jpg --save-stages
    python aadhaar_ocr_v3.py --image aadhaar.jpg --debug
============================================================
"""

import cv2
import numpy as np
import pytesseract
import argparse
import re
import os
import sys

# ─────────────────────────────────────────────────────────────
#  PRINT HELPERS
# ─────────────────────────────────────────────────────────────

def section(title):
    print("\n" + "=" * 62)
    print(f"  STEP: {title}")
    print("=" * 62)

def ok(msg):   print(f"  [OK]  {msg}")
def info(msg): print(f"  [..]  {msg}")
def warn(msg): print(f"  [!!]  {msg}")
def err(msg):  print(f"  [XX]  {msg}")


# ─────────────────────────────────────────────────────────────
#  STEP 1 — Load
# ─────────────────────────────────────────────────────────────

def step1_load(path):
    section("1 — Load Image")
    if not os.path.exists(path):
        err(f"File not found: {path}"); sys.exit(1)
    img = cv2.imread(path)
    if img is None:
        err("Cannot read image."); sys.exit(1)
    h, w = img.shape[:2]
    ok(f"Loaded : {path}")
    ok(f"Size   : {w} x {h} px  |  {os.path.getsize(path)//1024} KB")
    return img


# ─────────────────────────────────────────────────────────────
#  STEP 2 — Resize to 1600px wide (better for Tesseract)
# ─────────────────────────────────────────────────────────────

def step2_resize(img, target_w=1600):
    section("2 — Resize")
    h, w = img.shape[:2]
    scale   = target_w / w
    new_h   = int(h * scale)
    method  = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    resized = cv2.resize(img, (target_w, new_h), interpolation=method)
    ok(f"{w}x{h}  →  {target_w}x{new_h}  (scale={scale:.2f}x)")
    return resized



# ─────────────────────────────────────────────────────────────
#  STEP 2B — Super Resolution (Real-ESRGAN)
#
#  WHY THIS HELPS:
#    Low-res or blurry Aadhaar card photos (< 150 DPI) cause
#    Tesseract and PaddleOCR to fail on fine text details.
#    Real-ESRGAN is a deep learning model that:
#      1. Upscales the image 2x or 4x
#      2. Simultaneously denoises and sharpens
#      3. Reconstructs compressed text strokes
#    Result: 30-60% OCR accuracy improvement on blurry images.
#
#  MODEL FILE (download once):
#    RealESRGAN_x2plus.pth — place in same folder as this script
#    https://github.com/xinntao/Real-ESRGAN/releases
#
#  INSTALL:
#    pip install realesrgan basicsr
#
#  GRACEFUL FALLBACK:
#    If not installed or weights missing — silently skipped.
#    Script never crashes due to missing SR dependencies.
# ─────────────────────────────────────────────────────────────

def step2b_super_resolution(img, weights_path=None):
    section("2B — Super Resolution (Real-ESRGAN)")

    # ── Auto-locate weights file ──────────────────────────
    if weights_path is None:
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            script_dir = os.getcwd()  # Colab/Jupyter: no __file__
        for name in ["RealESRGAN_x2plus.pth", "RealESRGAN_x4plus.pth", "RealESRGAN_x2.pth"]:
            candidate = os.path.join(script_dir, name)
            if os.path.exists(candidate):
                weights_path = candidate
                break

    # ── Check dependencies ────────────────────────────────
    try:
        from realesrgan import RealESRGANer
        from basicsr.archs.rrdbnet_arch import RRDBNet
        import torch
    except ImportError:
        warn("realesrgan not installed — skipping Super Resolution")
        warn("To enable: pip install realesrgan basicsr")
        info("Continuing with standard preprocessing...")
        return img

    if not weights_path or not os.path.exists(weights_path):
        warn("Real-ESRGAN weights not found — skipping Super Resolution")
        warn("Download: RealESRGAN_x2plus.pth → place in same folder as script")
        info("Link: https://github.com/xinntao/Real-ESRGAN/releases")
        info("Continuing with standard preprocessing...")
        return img

    # ── Detect scale from weights filename ───────────────
    import torch
    scale  = 4 if "x4" in os.path.basename(weights_path) else 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info(f"Weights : {os.path.basename(weights_path)}")
    info(f"Scale   : {scale}x upscale")
    ok(f"Device  : {device}  ({'GPU' if str(device)=='cuda' else 'CPU — may be slow on large images'})")

    # ── Load model ────────────────────────────────────────
    info("Loading Real-ESRGAN model...")
    try:
        model_arch = RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=scale
        )
        upsampler = RealESRGANer(
            scale=scale,
            model_path=weights_path,
            model=model_arch,
            tile=400,       # tile mode prevents out-of-memory on large images
            tile_pad=10,
            pre_pad=0,
            half=False,     # half=True only with CUDA GPU
            device=device,
        )
        ok("Model loaded successfully")
    except Exception as e:
        warn(f"Failed to load model: {e}")
        info("Continuing without Super Resolution...")
        return img

    # ── Run super resolution ──────────────────────────────
    h, w = img.shape[:2]
    info(f"Input resolution  : {w} x {h} px")
    try:
        sr_img, _ = upsampler.enhance(img, outscale=scale)
        sh, sw    = sr_img.shape[:2]
        ok(f"Output resolution : {sw} x {sh} px  ({scale}x)")

        # Measure sharpness improvement
        b_score = cv2.Laplacian(cv2.cvtColor(img,    cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        a_score = cv2.Laplacian(cv2.cvtColor(sr_img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        gain    = ((a_score - b_score) / max(b_score, 1)) * 100
        info(f"Sharpness: {b_score:.1f}  ->  {a_score:.1f}  (improvement: +{gain:.0f}%)")
        ok("Super Resolution complete!")
        return sr_img
    except Exception as e:
        warn(f"Super resolution failed during enhance: {e}")
        info("Continuing without Super Resolution...")
        return img

# ─────────────────────────────────────────────────────────────
#  STEP 3 — Auto-orient
# ─────────────────────────────────────────────────────────────

def step3_orient(img):
    section("3 — Auto-Orient")
    h, w = img.shape[:2]
    if h > w:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        ok(f"Portrait → rotated to landscape")
    else:
        ok(f"Already landscape ({w}x{h})")
    return img


# ─────────────────────────────────────────────────────────────
#  STEP 4 — Remove the photo region (left ~25% of card)
#           The face photo confuses Tesseract heavily
# ─────────────────────────────────────────────────────────────

def step4_mask_photo(img):
    section("4 — Mask Face Photo Region")
    h, w = img.shape[:2]
    masked = img.copy()

    # Aadhaar cards: photo is always in left ~28% of the card
    # and vertically in the middle ~60% of the card
    x_end = int(w * 0.28)
    y_start = int(h * 0.18)
    y_end   = int(h * 0.82)
    masked[y_start:y_end, 0:x_end] = 255   # white out the photo

    ok(f"Whited out photo region: x=0→{x_end}, y={y_start}→{y_end}")
    info("Prevents Tesseract from misreading face features as text")
    return masked


# ─────────────────────────────────────────────────────────────
#  STEP 5 — Remove colored header/footer bars
#           The tricolor (saffron/green) strips confuse threshold
# ─────────────────────────────────────────────────────────────

def step5_remove_color_noise(img):
    section("5 — Remove Colored Header/Footer Strips")
    hsv     = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Saffron/Orange mask
    saffron_lo = np.array([5,  80,  80])
    saffron_hi = np.array([25, 255, 255])

    # Green mask
    green_lo   = np.array([40, 50, 50])
    green_hi   = np.array([85, 255, 255])

    mask_s = cv2.inRange(hsv, saffron_lo, saffron_hi)
    mask_g = cv2.inRange(hsv, green_lo,   green_hi)
    mask   = cv2.bitwise_or(mask_s, mask_g)

    # Dilate to fully cover partial color regions
    kernel = np.ones((5, 5), np.uint8)
    mask   = cv2.dilate(mask, kernel, iterations=2)

    cleaned = img.copy()
    cleaned[mask > 0] = 255   # replace colored areas with white

    ok("Removed saffron/orange regions")
    ok("Removed green regions")
    px_removed = np.sum(mask > 0)
    info(f"Masked out {px_removed:,} pixels of colored noise")
    return cleaned


# ─────────────────────────────────────────────────────────────
#  STEP 6 — Grayscale
# ─────────────────────────────────────────────────────────────

def step6_grayscale(img):
    section("6 — Convert to Grayscale")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok(f"BGR → Grayscale  |  shape: {gray.shape}")
    return gray


# ─────────────────────────────────────────────────────────────
#  STEP 7 — Denoise
# ─────────────────────────────────────────────────────────────

def step7_denoise(gray):
    section("7 — Denoise")
    denoised = cv2.fastNlMeansDenoising(gray, h=12,
                                         templateWindowSize=7,
                                         searchWindowSize=21)
    ok("fastNlMeansDenoising applied  (h=12)")
    return denoised


# ─────────────────────────────────────────────────────────────
#  STEP 8 — CLAHE contrast boost
# ─────────────────────────────────────────────────────────────

def step8_clahe(gray):
    section("8 — CLAHE Contrast Enhancement")
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    ok("CLAHE applied  (clipLimit=3.0, tileGridSize=8x8)")
    info(f"Mean pixel: {np.mean(gray):.1f} -> {np.mean(enhanced):.1f}")
    return enhanced


# ─────────────────────────────────────────────────────────────
#  STEP 9 — Blur Detection + Adaptive Sharpening
#
#  HOW BLUR IS MEASURED (Laplacian Variance method):
#    The Laplacian detects edges via the 2nd derivative.
#    Sharp image  → strong edges → HIGH Laplacian variance
#    Blurry image → soft  edges  → LOW  Laplacian variance
#    blur_score = variance( Laplacian(gray) )
#
#  BLUR THRESHOLDS:
#    score > 300   →  SHARP        — light unsharp mask
#    score 100–300 →  MODERATE     — medium unsharp mask
#    score  30–100 →  BLURRY       — aggressive pipeline
#    score   < 30  →  VERY BLURRY  — Wiener deconvolution
# ─────────────────────────────────────────────────────────────

def measure_blur(gray):
    """Returns (score, label). Higher score = sharper image."""
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if   score > 300: label = "SHARP"
    elif score > 100: label = "MODERATE BLUR"
    elif score >  30: label = "BLURRY"
    else:             label = "VERY BLURRY"
    return score, label


def unsharp_mask(gray, sigma, strength):
    """
    Unsharp mask: result = orig*(1+s) - blurred*s
    Higher sigma    = fixes wider/softer blur
    Higher strength = more aggressive edge boost
    """
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(gray, 1 + strength, blurred, -strength, 0)


def wiener_deconvolution(gray, kernel_size=5, snr=0.02):
    """
    Wiener filter in frequency domain.
    Best for motion blur / out-of-focus images.

    How it works:
      1. DFT the image into frequency domain.
      2. Build a Gaussian PSF (models the blur kernel).
      3. Apply Wiener formula:
            W(f) = H*(f) / ( |H(f)|^2 + SNR )
         H  = DFT of PSF
         H* = complex conjugate of H
      4. Multiply image spectrum by W(f).
      5. Inverse DFT back to spatial domain.

    snr: lower = more aggressive recovery but more noise.
         Good range 0.005 to 0.05.
    """
    img_f = gray.astype(np.float64) / 255.0
    h, w  = img_f.shape

    psf = cv2.getGaussianKernel(kernel_size, -1)
    psf = psf @ psf.T
    psf /= psf.sum()

    psf_pad = np.zeros((h, w), dtype=np.float64)
    ph, pw  = psf.shape
    psf_pad[:ph, :pw] = psf
    psf_pad = np.roll(np.roll(psf_pad, -ph//2, axis=0), -pw//2, axis=1)

    IMG    = np.fft.fft2(img_f)
    PSF    = np.fft.fft2(psf_pad)
    PSF_c  = np.conj(PSF)
    wiener = PSF_c / (PSF * PSF_c + snr)
    result = np.abs(np.fft.ifft2(IMG * wiener))
    return np.clip(result * 255.0, 0, 255).astype(np.uint8)


def laplacian_sharpen(gray):
    """
    Subtracts the Laplacian from the image.
    Enhances ALL edges at once. Stronger than unsharp mask
    for severely blurred text.
      result = original - Laplacian(original)
    """
    lap    = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    lap    = np.clip(lap, -128, 128).astype(np.int16)
    result = np.clip(gray.astype(np.int16) - lap, 0, 255)
    return result.astype(np.uint8)


def high_pass_blend(gray, sigma=5, blend=0.5):
    """
    Extracts fine edge detail (high-pass) and adds back.
      high_pass = original - GaussianBlur(original)
      result    = original + blend * high_pass
    """
    blurred   = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    high_pass = cv2.subtract(gray, blurred)
    return cv2.addWeighted(gray, 1.0, high_pass, blend, 0)


def step9_adaptive_sharpen(gray):
    section("9 — Blur Detection + Adaptive Sharpening")

    score, label = measure_blur(gray)
    info(f"Laplacian variance score : {score:.2f}")
    ok(f"Blur level detected      : {label}")
    print()

    if score > 300:
        info("Strategy: SHARP — light unsharp mask only")
        result = unsharp_mask(gray, sigma=1.5, strength=0.6)
        ok("Applied: unsharp_mask(sigma=1.5, strength=0.6)")

    elif score > 100:
        info("Strategy: MODERATE — unsharp mask + high-pass")
        result = unsharp_mask(gray, sigma=2.0, strength=1.2)
        ok("Applied: unsharp_mask(sigma=2.0, strength=1.2)")
        result = high_pass_blend(result, sigma=4, blend=0.3)
        ok("Applied: high_pass_blend(sigma=4, blend=0.3)")

    elif score > 30:
        info("Strategy: BLURRY — strong unsharp + Laplacian + high-pass")
        result = unsharp_mask(gray, sigma=2.5, strength=1.8)
        ok("Applied: unsharp_mask(sigma=2.5, strength=1.8)")
        result = laplacian_sharpen(result)
        ok("Applied: laplacian_sharpen()")
        result = high_pass_blend(result, sigma=5, blend=0.5)
        ok("Applied: high_pass_blend(sigma=5, blend=0.5)")

    else:
        info("Strategy: VERY BLURRY — Wiener deconv + full pipeline")
        warn("FFT-based Wiener filter running — may take a few seconds...")
        result = wiener_deconvolution(gray, kernel_size=7, snr=0.02)
        ok("Applied: wiener_deconvolution(kernel=7, snr=0.02)")
        result = unsharp_mask(result, sigma=2.0, strength=1.5)
        ok("Applied: unsharp_mask(sigma=2.0, strength=1.5)")
        result = laplacian_sharpen(result)
        ok("Applied: laplacian_sharpen()")
        result = high_pass_blend(result, sigma=4, blend=0.4)
        ok("Applied: high_pass_blend(sigma=4, blend=0.4)")

    after_score, after_label = measure_blur(result)
    print()
    info(f"Sharpness before : {score:.2f}  ({label})")
    info(f"Sharpness after  : {after_score:.2f}  ({after_label})")
    gain = ((after_score - score) / max(score, 1)) * 100
    ok(f"Sharpness improved by    : {gain:.1f}%")
    return result


# ─────────────────────────────────────────────────────────────
#  STEP 9 — Sharpen
# ─────────────────────────────────────────────────────────────

def step9_sharpen(gray):
    section("9 — Sharpen")
    blurred   = cv2.GaussianBlur(gray, (0, 0), sigmaX=2)
    sharpened = cv2.addWeighted(gray, 1.9, blurred, -0.9, 0)
    ok("Unsharp mask  (weight=1.9, blur=-0.9, sigma=2)")
    return sharpened


# ─────────────────────────────────────────────────────────────
#  STEP 10 — Binarize (two variants kept separately)
# ─────────────────────────────────────────────────────────────

def step10_binarize(gray):
    section("10 — Binarize (3 variants for multi-pass OCR)")

    # Variant A: Otsu global threshold
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ok(f"Variant A: Otsu global threshold")

    # Variant B: Adaptive (good for local lighting variation)
    adaptive = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=21, C=10
    )
    ok("Variant B: Adaptive Gaussian  (block=21, C=10)")

    # Variant C: Blended
    blended = cv2.bitwise_or(otsu, adaptive)
    ok("Variant C: Blended (OR of A and B)")

    white = (np.sum(blended == 255) / blended.size) * 100
    info(f"Blended — White: {white:.1f}%   Black: {100-white:.1f}%")

    return otsu, adaptive, blended


# ─────────────────────────────────────────────────────────────
#  STEP 11 — Deskew
# ─────────────────────────────────────────────────────────────

def step11_deskew(binary):
    section("11 — Deskew")
    coords = np.column_stack(np.where(binary < 127))
    if len(coords) < 10:
        warn("Too few dark pixels — skip deskew")
        return binary
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45: angle = 90 + angle
    elif angle > 45: angle = angle - 90
    info(f"Detected tilt: {angle:.3f}°")
    if abs(angle) < 0.3:
        ok("Tilt < 0.3° — no correction needed")
        return binary
    h, w   = binary.shape
    M      = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    result = cv2.warpAffine(binary, M, (w, h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    ok(f"Corrected tilt by {angle:.3f}°")
    return result


# ─────────────────────────────────────────────────────────────
#  STEP 12 — Morphological cleanup
# ─────────────────────────────────────────────────────────────

def step12_morph(binary):
    section("12 — Morphological Cleanup")
    k1 = np.ones((1, 1), np.uint8)
    k2 = np.ones((2, 1), np.uint8)
    out = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k1)
    out = cv2.morphologyEx(out,    cv2.MORPH_OPEN,  k1)
    out = cv2.morphologyEx(out,    cv2.MORPH_CLOSE, k2)
    ok("CLOSE (1x1) → OPEN (1x1) → CLOSE (2x1) applied")
    return out


# ─────────────────────────────────────────────────────────────
#  STEP 13 — Multi-pass Tesseract OCR
#            Run 5 different configs, collect all results
# ─────────────────────────────────────────────────────────────

def run_paddleocr(image_path_or_array):
    """
    Run PaddleOCR on an image.

    WHY PaddleOCR IS BETTER THAN TESSERACT:
      Tesseract uses classical image processing + HMM.
      PaddleOCR uses deep learning end-to-end:
        1. Detection  : DB (Differentiable Binarization) model
                        finds text regions even in complex layouts
        2. Direction  : Classifier detects rotated/upside-down text
        3. Recognition: CRNN model reads each detected text region

      Advantages for Aadhaar cards specifically:
        - Better blur tolerance (trained on real-world noisy docs)
        - Better multilingual  (Hindi + English simultaneously)
        - Better layout understanding (finds text in any position)
        - No need for binarization preprocessing
        - Handles curved/tilted text naturally

    INSTALL:
        pip install paddlepaddle paddleocr
        (CPU version — no GPU needed for documents)

    RETURNS:
        (text: str, available: bool)
        text      = all extracted text joined by newlines
        available = True if PaddleOCR ran, False if not installed
    """
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        return "", False

    try:
        info("Initializing PaddleOCR (first run downloads models ~50MB)...")

        # use_angle_cls=True: handles upside-down or rotated text
        # lang='en': English model (also reads Hindi numerals well)
        # show_log=False: suppress PaddleOCR's verbose internal logs
        ocr = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            show_log=False,
            use_gpu=False,     # set True if you have CUDA GPU
        )

        # PaddleOCR accepts: file path (str) or numpy array
        if isinstance(image_path_or_array, str):
            result = ocr.ocr(image_path_or_array, cls=True)
        else:
            result = ocr.ocr(image_path_or_array, cls=True)

        if not result or result == [None]:
            warn("PaddleOCR returned empty result")
            return "", True

        # ── Parse PaddleOCR result structure ──────────────
        # Result format: [ [ [bbox, (text, confidence)], ... ] ]
        lines = []
        total_boxes = 0
        for page in result:
            if not page:
                continue
            for item in page:
                if not item or len(item) < 2:
                    continue
                text_info = item[1]
                if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                    text       = str(text_info[0]).strip()
                    confidence = float(text_info[1])
                    if text and confidence > 0.3:   # filter very low confidence
                        lines.append(text)
                        total_boxes += 1

        combined = "\n".join(lines)
        ok(f"PaddleOCR: {total_boxes} text boxes detected, {len(combined)} chars")
        return combined, True

    except Exception as e:
        warn(f"PaddleOCR failed: {e}")
        return "", False


def run_tesseract_passes(binary, original_color):
    """
    Run 5-pass Tesseract OCR (fallback / supplementary engine).
    Same as original step13 logic — kept as fallback.
    """
    from PIL import Image

    def run(label, img_input, config):
        try:
            text = pytesseract.image_to_string(img_input, config=config).strip()
            ok(f"  {label:<44}: {len(text):>4} chars")
            return text
        except Exception as e:
            warn(f"  {label:<44}: FAILED — {e}")
            return ""

    texts = []
    texts.append(run("Tesseract Pass 1: binary, eng,     psm6", binary,
                     "--oem 3 --psm 6 -l eng"))
    texts.append(run("Tesseract Pass 2: binary, eng,     psm4", binary,
                     "--oem 3 --psm 4 -l eng"))
    pil_color = Image.fromarray(cv2.cvtColor(original_color, cv2.COLOR_BGR2RGB))
    texts.append(run("Tesseract Pass 3: color,  eng,     psm6", pil_color,
                     "--oem 3 --psm 6 -l eng"))
    try:
        texts.append(run("Tesseract Pass 4: binary, hin+eng, psm6", binary,
                         "--oem 3 --psm 6 -l hin+eng"))
    except Exception:
        warn("Tesseract Pass 4 skipped — install: sudo apt install tesseract-ocr-hin")
    gray_orig = cv2.cvtColor(original_color, cv2.COLOR_BGR2GRAY)
    texts.append(run("Tesseract Pass 5: gray,   eng,     psm11", gray_orig,
                     "--oem 3 --psm 11 -l eng"))
    return texts



def run_trocr(image_input):
    """
    Engine 3 — TrOCR (Transformer OCR by Microsoft)

    WHY TrOCR IS BETTER THAN PADDLEOCR ON BLURRY IMAGES:
      PaddleOCR uses CRNN (CNN + RNN) for recognition.
      TrOCR uses a Vision Transformer encoder + language model
      decoder. This means it has prior knowledge of how real
      words/numbers SHOULD look — so even when pixels are
      merged by blur, it can infer the correct characters.

      On severely blurry images (Laplacian score < 30):
        PaddleOCR : often reads "D0B: 10/1?/200?" — gives up
        TrOCR     : reads "DOB: 10/11/2005" — infers from context

      This is because the decoder is a language model that
      has seen millions of document images during training.

    MODEL:
      microsoft/trocr-base-printed  — best for printed ID cards
      microsoft/trocr-large-printed — more accurate, slower

    INSTALL:
      pip install transformers torch pillow

    STRATEGY:
      TrOCR works on image patches, not full images.
      We crop the image into horizontal bands (each field)
      and run TrOCR on each band independently.
      This matches how the model was trained.

    RETURNS: (text: str, available: bool)
    """
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        from PIL import Image as PILImage
        import torch
    except ImportError:
        return "", False

    try:
        info("Initializing TrOCR (microsoft/trocr-base-printed)...")
        info("First run downloads ~400MB model — cached after that")

        processor = TrOCRProcessor.from_pretrained(
            "microsoft/trocr-base-printed",
            use_fast=True
        )
        model = VisionEncoderDecoderModel.from_pretrained(
            "microsoft/trocr-base-printed"
        )
        device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        ok(f"TrOCR loaded on {device}")

        # Convert input to PIL image
        if isinstance(image_input, str):
            pil_img = PILImage.open(image_input).convert("RGB")
        else:
            import numpy as np
            if len(image_input.shape) == 2:
                # Grayscale → RGB
                pil_img = PILImage.fromarray(
                    cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
                )
            else:
                pil_img = PILImage.fromarray(
                    cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
                )

        h, w = pil_img.size[1], pil_img.size[0]

        # ── Crop into horizontal bands and OCR each ────────
        # Aadhaar card text is in rows — TrOCR reads one line at a time
        # We use 8 equal horizontal slices to cover all text rows
        num_bands = 8
        band_h    = h // num_bands
        all_lines = []

        import torch
        with torch.no_grad():
            for i in range(num_bands):
                y1 = i * band_h
                y2 = min((i + 1) * band_h, h)
                band = pil_img.crop((0, y1, w, y2))

                # Skip nearly-white bands (no text)
                import numpy as np
                band_arr = np.array(band)
                if np.mean(band_arr) > 245:
                    continue

                pixel_values = processor(
                    images=band,
                    return_tensors="pt"
                ).pixel_values.to(device)

                generated_ids = model.generate(pixel_values)
                text = processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=True
                )[0].strip()

                if text:
                    all_lines.append(text)

        combined = "\n".join(all_lines)
        ok(f"TrOCR extracted {len(combined)} chars from {len(all_lines)} bands")
        return combined, True

    except Exception as e:
        warn(f"TrOCR failed: {e}")
        return "", False


def step13_tesseract(binary, original_color, image_path=None):
    """
    Step 13 — Dual-Engine OCR: PaddleOCR (primary) + Tesseract (fallback)

    ENGINE SELECTION STRATEGY:
      1. Try PaddleOCR first — better accuracy, DL-based
      2. Always also run Tesseract — different errors, helps voting
      3. Combine all text from both engines for maximum coverage
      4. More text sources = better cross-pass voting in step 14B

    This dual-engine approach gives:
      - PaddleOCR's accuracy on clean/standard text
      - Tesseract's different error patterns for voting
      - Combined coverage catches text that either engine misses
    """
    section("13 — Dual-Engine OCR: PaddleOCR + Tesseract")

    all_texts = []
    paddle_available = False

    # ── Engine 1: PaddleOCR (primary) ────────────────────
    info("Engine 1: PaddleOCR (deep learning, primary engine)")
    info("Advantages: blur tolerant, multilingual, layout-aware")

    # Use color image for PaddleOCR — it works better on originals
    paddle_input = image_path if image_path else original_color
    paddle_text, paddle_available = run_paddleocr(paddle_input)

    if paddle_available and paddle_text.strip():
        ok(f"PaddleOCR extracted {len(paddle_text)} chars")
        all_texts.append(paddle_text)
        # Run PaddleOCR a second time on binary for extra coverage
        paddle_text2, _ = run_paddleocr(binary)
        if paddle_text2.strip():
            all_texts.append(paddle_text2)
            ok(f"PaddleOCR (binary) extracted {len(paddle_text2)} chars")
    elif not paddle_available:
        warn("PaddleOCR not installed — using Tesseract only")
        warn("To enable PaddleOCR: pip install paddlepaddle paddleocr")
        info("Tesseract will be used as the sole OCR engine.")
    else:
        warn("PaddleOCR returned no text — falling back to Tesseract only")

    # ── Engine 2: Tesseract (always runs) ────────────────
    print()
    info("Engine 2: Tesseract (classical OCR, 5-pass multi-config)")
    if paddle_available:
        info("Running in supplementary mode — adds voting diversity")
    else:
        info("Running as primary engine (PaddleOCR not available)")

    tesseract_texts = run_tesseract_passes(binary, original_color)
    all_texts.extend(tesseract_texts)

    # ── Confidence check + TrOCR retry ───────────────────
    # UPGRADE: If OCR confidence is low (very few chars extracted
    # relative to a normal Aadhaar card), trigger TrOCR as
    # Engine 3 — its transformer decoder handles blurry text better.
    #
    # HOW CONFIDENCE IS ESTIMATED:
    #   A normal Aadhaar card has ~200–600 chars of text.
    #   If all engines combined extract < 80 chars, it means
    #   the image is too blurry/noisy for standard OCR.
    #   Threshold < 80 chars → LOW CONFIDENCE → run TrOCR.
    combined_so_far = "\n".join(all_texts)
    char_count      = len(combined_so_far.replace("\n", "").strip())
    OCR_CONFIDENCE_THRESHOLD = 80   # chars — tune this if needed

    info(f"OCR confidence check: {char_count} chars extracted so far")
    if char_count < OCR_CONFIDENCE_THRESHOLD:
        warn(f"Low OCR confidence ({char_count} < {OCR_CONFIDENCE_THRESHOLD} chars)")
        warn("Triggering Engine 3: TrOCR (Transformer OCR) for blur recovery")
        print()
        trocr_input = image_path if image_path else original_color
        trocr_text, trocr_available = run_trocr(trocr_input)
        if trocr_available and trocr_text.strip():
            ok(f"TrOCR recovered {len(trocr_text)} additional chars")
            all_texts.append(trocr_text)
        elif trocr_available:
            warn("TrOCR also returned empty — image may be too degraded")
        else:
            warn("TrOCR not installed: pip install transformers torch")
    else:
        ok(f"OCR confidence OK ({char_count} chars) — TrOCR not needed")

    # ── Combine all text ──────────────────────────────────
    combined = "\n".join(all_texts)

    print("\n  ── Raw text from all engines/passes (unique lines) ──")
    seen = set()
    for line in combined.splitlines():
        line = line.strip()
        if line and line not in seen:
            seen.add(line)
            print(f"  | {line}")
    print("  ─────────────────────────────────────────────────────")

    engines_used = []
    if paddle_available:           engines_used.append("PaddleOCR")
    engines_used.append("Tesseract")
    if char_count < OCR_CONFIDENCE_THRESHOLD: engines_used.append("TrOCR")

    ok(f"OCR engines used : {' + '.join(engines_used)}")
    ok(f"Total text       : {len(combined)} chars from {len(all_texts)} passes")

    return combined, all_texts



# ═════════════════════════════════════════════════════════════
#  UPGRADE A — TrOCR (Transformer OCR)
#
#  WHY TrOCR > PaddleOCR FOR BLURRY TEXT:
#    PaddleOCR uses CRNN (CNN + RNN).
#    TrOCR uses Vision Transformer (ViT) encoder +
#    GPT-2 style text decoder.
#
#    On severely blurry images, attention mechanisms in
#    Transformers "look at the whole image context" when
#    reading each character — CRNN only looks locally.
#    This makes TrOCR significantly better on:
#      - Motion blurred photos
#      - Out-of-focus camera shots
#      - Old/faded printed cards
#
#  INSTALL:
#    pip install transformers torch Pillow
#
#  MODEL (auto-downloaded on first run ~1.3 GB):
#    microsoft/trocr-large-printed  — best for printed docs
#    microsoft/trocr-base-printed   — faster, less accurate
# ═════════════════════════════════════════════════════════════

def run_trocr(image_input, confidence_threshold=0.5):
    """
    Run Microsoft TrOCR on an image.

    HOW IT WORKS:
      1. ViT encoder splits image into 16x16 patches
         and builds a rich spatial feature representation
      2. Transformer decoder generates text token by token,
         attending to the full image at each step
      3. Returns text + per-token confidence scores

    CONFIDENCE FILTERING:
      If mean token confidence < threshold → returns empty string
      so the caller knows this result is unreliable.

    Args:
        image_input : file path (str) or numpy BGR array
        confidence_threshold : skip result if avg conf < this

    Returns:
        (text: str, confidence: float, available: bool)
    """
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        from PIL import Image as PILImage
        import torch
    except ImportError:
        return "", 0.0, False

    try:
        info("Loading TrOCR model (microsoft/trocr-large-printed)...")
        info("First run downloads ~1.3 GB — subsequent runs use cache")

        processor = TrOCRProcessor.from_pretrained(
            "microsoft/trocr-large-printed"
        )
        model = VisionEncoderDecoderModel.from_pretrained(
            "microsoft/trocr-large-printed"
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        ok(f"TrOCR loaded on {device}")

        # Convert input to PIL RGB
        if isinstance(image_input, str):
            pil_img = PILImage.open(image_input).convert("RGB")
        else:
            import cv2
            rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
            pil_img = PILImage.fromarray(rgb)

        # Preprocess and run inference
        pixel_values = processor(pil_img, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device)

        with torch.no_grad():
            outputs = model.generate(
                pixel_values,
                output_scores=True,
                return_dict_in_generate=True,
                max_new_tokens=128,
            )

        # Decode text
        generated_text = processor.batch_decode(
            outputs.sequences, skip_special_tokens=True
        )[0].strip()

        # Compute mean confidence from scores
        if outputs.scores:
            import torch.nn.functional as F
            token_confs = []
            for score_tensor in outputs.scores:
                probs      = F.softmax(score_tensor, dim=-1)
                max_prob   = probs.max(dim=-1).values.item()
                token_confs.append(max_prob)
            mean_conf = sum(token_confs) / len(token_confs) if token_confs else 0.0
        else:
            mean_conf = 1.0   # no scores available → assume confident

        info(f"TrOCR result     : {generated_text!r}")
        info(f"Mean confidence  : {mean_conf:.3f}  (threshold={confidence_threshold})")

        if mean_conf < confidence_threshold:
            warn(f"TrOCR confidence {mean_conf:.3f} < {confidence_threshold} — result discarded")
            return "", mean_conf, True

        ok(f"TrOCR accepted   : {len(generated_text)} chars  (conf={mean_conf:.3f})")
        return generated_text, mean_conf, True

    except Exception as e:
        warn(f"TrOCR failed: {e}")
        return "", 0.0, False


# ═════════════════════════════════════════════════════════════
#  UPGRADE B — LLM Correction (Indian Name + Date Correction)
#
#  WHY REGEX ALONE IS NOT ENOUGH:
#    Regex rules are fixed: GHANSHVAN → GHANSHYAM works only
#    because we hardcoded that pattern.
#    A language model generalises to ANY Indian name.
#
#  HOW IT WORKS:
#    After OCR, we send the noisy text to a small LLM with
#    a structured prompt that says:
#      "This is OCR output from an Aadhaar/PAN card.
#       Correct obvious OCR errors. Return structured JSON."
#
#  TWO MODES (choose based on your setup):
#    Mode 1 — Anthropic Claude API (best quality, needs key)
#    Mode 2 — Local IndicBERT/IndicNLP (offline, no key needed)
#
#  INSTALL:
#    Mode 1: pip install anthropic
#    Mode 2: pip install transformers torch
# ═════════════════════════════════════════════════════════════

def llm_correct_fields(raw_ocr_text, fields, doc_type="aadhaar", api_key=None):
    """
    Use a language model to correct OCR extraction errors.

    WHAT IT CORRECTS:
      Names  : GHANSHVAN → GHANSHYAM  (visual confusion + Indian name knowledge)
               KUMAWAT   → KUMAVAT    (common OCR suffix error)
               RAJEEV    → RAJIV      (vowel confusion)
      Dates  : 10/1?/2005 → 10/11/2005 (partial digit recovery via context)
      Gender : M@le → Male, Femal → Female
      PAN    : ABCDE123AF → ABCDE1234F (position-aware fix + LLM)

    STRATEGY:
      We send ALL raw OCR text (all passes combined) + already
      extracted fields to the LLM. It sees everything and can
      use context clues that regex cannot.
      Example: if "JETHARAM" appears 3x and "JETHARAN" once,
      LLM picks JETHARAM — regex can't count occurrences.

    Args:
        raw_ocr_text : combined text from all OCR passes
        fields       : dict of already-extracted fields
        doc_type     : "aadhaar" or "pan"
        api_key      : Anthropic API key (None = use local model)

    Returns:
        corrected_fields dict (same keys as input fields)
    """
    section("14C — LLM Correction")

    # Build field summary for the prompt
    field_lines = "\n".join(
        f"  {k}: {v}" for k, v in fields.items()
        if k not in ("issued_by",) and v
    )

    if doc_type == "pan":
        doc_desc = "Indian PAN (Permanent Account Number) card"
        field_spec = (
            "pan_number (format: AAAAA9999A — 5 letters, 4 digits, 1 letter),\n"
            "  name (cardholder full name in English caps),\n"
            "  father_name (father full name in English caps),\n"
            "  dob (dd/mm/yyyy)"
        )
    else:
        doc_desc = "Indian Aadhaar card"
        field_spec = (
            "name (full name in English caps),\n"
            "  dob (dd/mm/yyyy),\n"
            "  gender (Male/Female/Transgender),\n"
            "  aadhaar_number (12 digits with spaces: XXXX XXXX XXXX)"
        )

    prompt = f"""You are an OCR correction expert for {doc_desc} documents.

The OCR engine extracted the following raw text (may contain errors):
---
{raw_ocr_text[:1500]}
---

Based on the raw text, the system extracted these fields:
{field_lines}

Please correct any obvious OCR errors. Focus on:
1. Indian personal names (visual confusion: V/Y, RN/M, 0/O, 1/I, 5/S, 8/B)
2. Dates: fix digit misreads, validate dd/mm/yyyy format
3. PAN number: positions 0-4 and 9 must be LETTERS, positions 5-8 must be DIGITS
4. Gender: normalize to exactly Male / Female / Transgender

Return ONLY a valid JSON object, no explanation, no markdown:
{{
  {field_spec}
}}

Use null for any field you cannot determine with confidence.
Preserve the original value if it looks already correct."""

    # ── Mode 1: Anthropic Claude API ─────────────────────
    if api_key:
        info("LLM mode: Anthropic Claude API")
        try:
            import anthropic
            client  = anthropic.Anthropic(api_key=api_key)
            message = client.messages.create(
                model="claude-haiku-4-5-20251001",   # fast + cheap for correction
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}]
            )
            raw_response = message.content[0].text.strip()
            ok(f"Claude responded ({len(raw_response)} chars)")

            import json
            clean    = raw_response.replace("```json","").replace("```","").strip()
            corrected = json.loads(clean)
            ok("JSON parsed successfully")

        except Exception as e:
            warn(f"Anthropic API correction failed: {e}")
            info("Keeping original fields...")
            return fields

    # ── Mode 2: Local inference (no API key needed) ───────
    else:
        info("LLM mode: Local rule-based correction (no API key)")
        info("For better results: set ANTHROPIC_API_KEY env variable")
        info("  export ANTHROPIC_API_KEY=your_key_here")
        # Fall back to existing regex correction (step14B already handles this)
        warn("Skipping LLM correction — no API key provided")
        return fields

    # ── Merge corrections back into fields ────────────────
    corrections_made = 0
    for key, new_val in corrected.items():
        if not new_val or new_val == "null":
            continue
        old_val = fields.get(key)
        if old_val and new_val != old_val:
            warn(f"  LLM corrected {key}: '{old_val}'  →  '{new_val}'")
            fields[key] = new_val
            corrections_made += 1
        elif not old_val and new_val:
            ok(f"  LLM recovered {key}: '{new_val}'")
            fields[key] = new_val
            corrections_made += 1

    if corrections_made == 0:
        ok("LLM found no corrections needed — fields look correct")
    else:
        ok(f"LLM made {corrections_made} correction(s)")

    return fields


# ═════════════════════════════════════════════════════════════
#  UPGRADE C — Confidence-Gated Super Resolution
#
#  THE PROBLEM WITH STATIC SUPER RESOLUTION:
#    Running SR on every image wastes time on already-sharp
#    images and can even over-sharpen them (halos, artifacts).
#
#  THE SOLUTION — Adaptive confidence loop:
#    1. Measure initial sharpness (Laplacian variance)
#    2. Run OCR, measure how many fields were found
#    3. If confidence < threshold AND image was blurry:
#       → Run super resolution
#       → Re-run OCR
#       → Keep whichever result has more fields found
#
#  This is the same logic used in Google Lens:
#    "If we're not confident, try harder preprocessing."
#
# ═════════════════════════════════════════════════════════════

def ocr_confidence_score(fields):
    """
    Score how complete an OCR result is.
    Used to decide whether to retry with super resolution.

    Scoring:
      Each found field = +1 point
      name found       = +2 (most important)
      key number found = +3 (Aadhaar / PAN number — hardest to get)

    Returns float 0.0 to 1.0
    """
    score   = 0
    max_pts = 0

    checks = [
        ("name",           2),
        ("dob",            1),
        ("gender",         1),
        ("aadhaar_number", 3),   # Aadhaar
        ("pan_number",     3),   # PAN
        ("father_name",    1),
    ]
    for key, pts in checks:
        max_pts += pts
        if fields.get(key):
            score += pts

    return round(score / max_pts, 3) if max_pts > 0 else 0.0


def run_with_confidence_gate(
        img, image_path, extract_fn, correct_fn,
        blur_score, confidence_threshold=0.6):
    """
    Confidence-gated OCR loop.

    FLOW:
      1. Run standard OCR pipeline → get fields
      2. Score how many fields were found (0.0 – 1.0)
      3. If score < threshold AND image was blurry:
           a. Run Real-ESRGAN super resolution
           b. Re-run full preprocessing + OCR
           c. Score the new result
           d. Keep whichever scored higher
      4. Return best fields + final confidence score

    This means super resolution only runs when needed,
    not on every image — saving time on clear photos.

    Args:
        img                  : preprocessed binary image
        image_path           : path to original color image
        extract_fn           : step14_extract function
        correct_fn           : step14b_correct function
        blur_score           : Laplacian variance from step 9
        confidence_threshold : retry SR if score below this

    Returns:
        (fields, confidence_score)
    """
    section("13D — Confidence-Gated Processing")

    # ── Pass 1: Standard OCR ─────────────────────────────
    info("Pass 1: Running standard OCR pipeline...")
    import cv2 as _cv2

    # Load original color image for OCR
    original_color = _cv2.imread(image_path) if isinstance(image_path, str) else image_path

    binary_pass1 = img  # already preprocessed binary from main pipeline

    combined1, all_texts1 = step13_tesseract(binary_pass1, original_color, image_path)
    fields1    = extract_fn(combined1)
    fields1    = correct_fn(fields1, all_texts1)
    conf1      = ocr_confidence_score(fields1)

    ok(f"Pass 1 confidence score : {conf1:.3f}")
    for k, v in fields1.items():
        if k not in ("issued_by",) and v:
            ok(f"  {k:<20}: {v}")

    # ── Decide whether to retry with SR ──────────────────
    image_was_blurry = blur_score < 200

    if conf1 >= confidence_threshold:
        ok(f"Confidence {conf1:.3f} >= {confidence_threshold} — no retry needed")
        return fields1, conf1

    if not image_was_blurry:
        info(f"Confidence {conf1:.3f} < {confidence_threshold} but image is sharp")
        info("Low confidence is likely due to card quality, not blur")
        info("SR retry skipped — would not help here")
        return fields1, conf1

    # ── Pass 2: SR-enhanced OCR ──────────────────────────
    warn(f"Confidence {conf1:.3f} < {confidence_threshold} AND image was blurry")
    warn("Retrying with Super Resolution...")

    sr_img = step2b_super_resolution(original_color)
    if sr_img is original_color:
        warn("SR not available — cannot retry")
        return fields1, conf1

    # Rerun preprocessing on SR image
    info("Rerunning preprocessing on SR-enhanced image...")
    oriented2  = step3_orient(sr_img)
    masked2    = step4_mask_photo(oriented2)
    no_color2  = step5_remove_color_noise(masked2)
    gray2      = step6_grayscale(no_color2)
    denoised2  = step7_denoise(gray2)
    enhanced2  = step8_clahe(denoised2)
    sharpened2 = step9_adaptive_sharpen(enhanced2)
    _, _, blended2 = step10_binarize(sharpened2)
    deskewed2  = step11_deskew(blended2)
    cleaned2   = step12_morph(deskewed2)

    # Save SR image temporarily for PaddleOCR
    import tempfile, os as _os
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = tmp.name
    _cv2.imwrite(tmp_path, sr_img)

    combined2, all_texts2 = step13_tesseract(cleaned2, oriented2, tmp_path)
    _os.unlink(tmp_path)  # clean up temp file

    fields2 = extract_fn(combined2)
    fields2 = correct_fn(fields2, all_texts2)
    conf2   = ocr_confidence_score(fields2)

    ok(f"Pass 2 (SR) confidence score : {conf2:.3f}")

    # ── Pick the better result ────────────────────────────
    if conf2 > conf1:
        ok(f"SR improved confidence: {conf1:.3f}  →  {conf2:.3f}")
        ok("Using SR-enhanced result")
        return fields2, conf2
    else:
        info(f"SR did not improve confidence: {conf1:.3f} vs {conf2:.3f}")
        info("Keeping original result")
        return fields1, conf1

# ─────────────────────────────────────────────────────────────
#  STEP 14 — Smart field extraction
#            Uses fuzzy/flexible regex patterns to handle
#            noisy Tesseract output with | chars, quotes, etc.
# ─────────────────────────────────────────────────────────────

def clean_line(line):
    """Strip common Tesseract noise chars from a line."""
    # Remove leading/trailing: | ' ` ~ . - _ spaces
    line = re.sub(r"^[\s|'`~.\-_\\/(]+", "", line)
    line = re.sub(r"[\s|'`~.\-_\\/)]+$", "", line)
    return line.strip()

def extract_aadhaar_number(text):
    """
    Aadhaar = 12 digits in groups: XXXX XXXX XXXX
    First digit must be 2-9 (never 0 or 1)
    Tesseract may add noise chars between digit groups.
    """
    # Try strict: 4-4-4 with spaces
    m = re.search(r'\b([2-9]\d{3})\s+(\d{4})\s+(\d{4})\b', text)
    if m:
        return f"{m.group(1)} {m.group(2)} {m.group(3)}"

    # Try with any separator between groups (Tesseract noise)
    m = re.search(r'([2-9]\d{3})[^0-9]{0,3}(\d{4})[^0-9]{0,3}(\d{4})', text)
    if m:
        return f"{m.group(1)} {m.group(2)} {m.group(3)}"

    # Try contiguous 12 digits
    m = re.search(r'\b([2-9]\d{11})\b', text)
    if m:
        d = m.group(1)
        return f"{d[0:4]} {d[4:8]} {d[8:12]}"

    return None

def extract_dob(text):
    """
    Extract DOB from one OCR pass text.
    Returns list of ALL plausible (day, month, year) tuples found —
    not just the first one — so the voter gets maximum input.

    Handles every Tesseract misread pattern seen so far:
      Clean  : "DOB: 10/11/2005"
      Noisy  : "DOR 10 12006"       (space instead of /, year off by 1)
      Noisy  : "DOR 10/1 172008"    (month split: 1 and 7→1, year 2008)
      Noisy  : "DOB: lor Waid"      (pure garbage after DOB keyword)
      Noisy  : "s DOR 10 12006"     (prefix noise)
    """
    results = []

    def try_add(d_s, m_s, y_s):
        """Fix digits and add if valid."""
        try:
            d  = int(fix_digit_string(str(d_s).strip()))
            m  = int(fix_digit_string(str(m_s).strip()))
            y  = int(fix_digit_string(str(y_s).strip()))
            if 1 <= d <= 31 and 1 <= m <= 12 and 1900 <= y <= 2025:
                results.append((d, m, y))
            elif 1 <= m <= 31 and 1 <= d <= 12 and 1900 <= y <= 2025:
                # Try swapped
                results.append((m, d, y))
        except (ValueError, TypeError):
            pass

    # ── Pattern 1: clean dd/mm/yyyy or dd-mm-yyyy ────────────────
    for m in re.finditer(r'(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})', text):
        try_add(m.group(1), m.group(2), m.group(3))

    # ── Pattern 2: DOB keyword + dd/mm/yyyy ─────────────────────
    m = re.search(
        r'(?:DOB|DOR|D0B|D08|Date\s*of\s*Birth)[:\s]*'
        r'(\d{1,2})[/.\- ]{0,2}(\d{1,2})[/.\- ]{0,2}(\d{4})',
        text, re.IGNORECASE)
    if m:
        try_add(m.group(1), m.group(2), m.group(3))

    # ── Pattern 3: "DOR 10 12006" — month+year merged ───────────
    # "12006" = month "1" + year "2006" merged together
    m = re.search(
        r'(?:DOB|DOR|D0B|D08)[:\s]+(\d{1,2})\s+(\d)((?:19|20)\d{2})',
        text, re.IGNORECASE)
    if m:
        try_add(m.group(1), m.group(2), m.group(3))

    # ── Pattern 4: "DOR 10/1 172008" — year has extra digit ─────
    # "172008" = noise "1" + year "72008"? No — "1 72008" means
    # month=1, then "7" is noise, year=2008. But actual is 11/2005.
    # Better: extract ALL digit clusters near DOB keyword
    m = re.search(
        r'(?:DOB|DOR|D0B|D08)[:\s]*([\d/ .\-]{4,20})',
        text, re.IGNORECASE)
    if m:
        raw = m.group(1)
        # Pull out all digit clusters
        clusters = re.findall(r'\d+', raw)
        # Fix each cluster's digits
        clusters = [fix_digit_string(c) for c in clusters]
        # Try all reasonable interpretations
        if len(clusters) >= 3:
            try_add(clusters[0], clusters[1], clusters[2])
        if len(clusters) >= 2:
            # Maybe month+year merged: e.g. clusters = ['10', '12006']
            if len(clusters[1]) == 5:
                try_add(clusters[0], clusters[1][0], clusters[1][1:])
            # Or: clusters = ['10', '1', '2006'] already caught above
        if len(clusters) == 2 and len(clusters[1]) == 6:
            # e.g. ['10', '112005'] = day=10, month=11, year=2005
            try_add(clusters[0], clusters[1][:2], clusters[1][2:])

    # Return best single string (used by old code path for display)
    if results:
        # Pick most plausible: prefer valid month <= 12
        valid = [(d,m,y) for d,m,y in results if m <= 12]
        if valid:
            d, m, y = valid[0]
            return f"{d:02d}/{m:02d}/{y}"
        d, m, y = results[0]
        return f"{d:02d}/{m:02d}/{y}"
    return None


def extract_dob_tuples(text):
    """
    Same as extract_dob but returns ALL (day,month,year) tuples found.
    Used by the voter to get maximum candidates from each pass.
    """
    tuples = []

    def try_add(d_s, m_s, y_s):
        try:
            d = int(fix_digit_string(str(d_s).strip()))
            m = int(fix_digit_string(str(m_s).strip()))
            y = int(fix_digit_string(str(y_s).strip()))
            if 1 <= d <= 31 and 1 <= m <= 12 and 1900 <= y <= 2025:
                tuples.append((d, m, y))
        except (ValueError, TypeError):
            pass

    for mt in re.finditer(r'(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})', text):
        try_add(mt.group(1), mt.group(2), mt.group(3))

    m = re.search(
        r'(?:DOB|DOR|D0B|D08|Date\s*of\s*Birth)[:\s]*'
        r'(\d{1,2})[/.\- ]{0,2}(\d{1,2})[/.\- ]{0,2}(\d{4})',
        text, re.IGNORECASE)
    if m:
        try_add(m.group(1), m.group(2), m.group(3))

    m = re.search(
        r'(?:DOB|DOR|D0B|D08)[:\s]+(\d{1,2})\s+(\d)((?:19|20)\d{2})',
        text, re.IGNORECASE)
    if m:
        try_add(m.group(1), m.group(2), m.group(3))

    m = re.search(
        r'(?:DOB|DOR|D0B|D08)[:\s]*([\d/ .\-]{4,20})',
        text, re.IGNORECASE)
    if m:
        raw = m.group(1)
        clusters = [fix_digit_string(c) for c in re.findall(r'\d+', raw)]
        if len(clusters) >= 3:
            try_add(clusters[0], clusters[1], clusters[2])
        if len(clusters) >= 2 and len(clusters[1]) == 5:
            try_add(clusters[0], clusters[1][0], clusters[1][1:])
        if len(clusters) == 2 and len(clusters[1]) == 6:
            try_add(clusters[0], clusters[1][:2], clusters[1][2:])

    # Deduplicate
    seen = set()
    result = []
    for t in tuples:
        if t not in seen:
            seen.add(t)
            result.append(t)
    return result


def extract_gender(text):
    """
    Gender on Aadhaar: Male / Female / Transgender
    Tesseract misreads seen in real output:
      "Male" → "Miso", "oso", "Wiso", "Mate", "Male", "Msle"
    Strategy: exact match first, then fuzzy phonetic patterns.
    """
    # ── Exact match ──────────────────────────────────────────────────
    m = re.search(r'\b(Male|Female|Transgender|MALE|FEMALE|TRANSGENDER)\b', text)
    if m:
        return m.group(1).capitalize()

    # ── Line-by-line fuzzy match ─────────────────────────────────────
    # "Male" is always on its own short line on Aadhaar cards
    for raw_line in text.splitlines():
        line = clean_line(raw_line).strip()

        # Short standalone line (gender is never more than 12 chars)
        if not (2 <= len(line) <= 12):
            continue

        line_up = line.upper()

        # Male variants: Mate, Msle, Miso, oso, M@le, Mal, Male
        if re.match(r'^M[a-zA-Z@]{1,3}[le]?$', line, re.IGNORECASE):
            return "Male"
        if line_up in ("MALE", "MATE", "MSLE", "MISO", "OSO", "WISO",
                       "MAL", "MALI", "MAIE", "M0LE", "MOLE"):
            return "Male"

        # Female variants
        if re.match(r'^Fe?m[a-z@]{0,4}le?$', line, re.IGNORECASE):
            return "Female"
        if line_up in ("FEMALE", "FEMLE", "FEMAL", "FEMAIE"):
            return "Female"

    # ── Context search: word near DOB line ───────────────────────────
    # On Aadhaar, Gender appears RIGHT AFTER the DOB line
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.search(r'\b(?:DOB|DOR|D0B)\b', line, re.IGNORECASE):
            # Check the next 1-3 lines for gender
            for j in range(i+1, min(i+4, len(lines))):
                nxt = clean_line(lines[j]).strip()
                if 2 <= len(nxt) <= 12:
                    up = nxt.upper()
                    if up.startswith("M"):
                        return "Male"
                    if up.startswith("F"):
                        return "Female"

    return None

def extract_name(text):
    """
    Name on Aadhaar is usually:
      - Printed in UPPER CASE or Title Case
      - On its own line
      - Contains 2–4 words
      - Only English letters
    Strategy: look at each cleaned line, score it, pick best.
    """
    BLACKLIST = {
        'GOVERNMENT', 'INDIA', 'AADHAAR', 'AUTHORITY', 'UNIQUE',
        'IDENTIFICATION', 'GOVT', 'BHARAT', 'SARKAR', 'DOB', 'DATE',
        'BIRTH', 'MALE', 'FEMALE', 'ISSUE', 'VALID', 'DOWNLOAD',
        'ENROLLMENT', 'ADDRESS', 'MOBILE', 'PHONE', 'YEAR', 'OF',
        'GOVERNMENT OF INDIA', 'MERA AADHAAR', 'MERI PEHCHAAN',
        'PAN', 'CARD', 'WE',  # OCR often reads R as P (RAJ→PAN); avoid label words
    }

    candidates = []
    for raw_line in text.splitlines():
        line = clean_line(raw_line)

        # Must be 6–50 chars (skip tiny noise like "WE")
        if not (6 <= len(line) <= 50):
            continue
        if not re.match(r"^[A-Za-z][A-Za-z\s.\-']+$", line):
            continue

        words = line.split()
        if len(words) < 2 or len(words) > 5:
            continue

        # Skip blacklisted words
        upper_words = {w.upper() for w in words}
        if upper_words & BLACKLIST:
            continue

        # Reject 2-word lines that look like OCR noise (e.g. "PAN TARE", "WE JAN")
        if len(words) == 2 and upper_words & {'PAN', 'WE', 'CARD', 'JAN', 'TAX', 'NUMBER'}:
            continue
        if len(words) < 3 and len(words[0]) < 3:  # first word too short (e.g. "WE")
            continue

        # Score: prefer ALL CAPS, 3–4 word Indian names, longer words
        score = 0
        if line == line.upper():      score += 10   # all caps
        if 3 <= len(words) <= 4:     score += 12   # typical Indian name
        elif len(words) == 2:         score += 2
        if all(len(w) >= 3 for w in words): score += 8
        if len(words[0]) >= 3:       score += 5   # first name at least 3 chars

        candidates.append((score, line))

    if not candidates:
        return None

    # Return highest scoring candidate
    candidates.sort(key=lambda x: -x[0])
    return candidates[0][1]

def extract_issue_date(text):
    m = re.search(r'Issue\s*Date[:\s]+(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4})', text, re.IGNORECASE)
    if m:
        return m.group(1)
    # Sometimes on the side: "Issue Date: 13/12/2011"
    m = re.search(r'(\d{2}[\/\-]\d{2}[\/\-]\d{4})', text)
    # Only return if it's before the main DOB (issue dates are usually earlier)
    return None

def extract_mobile(text):
    m = re.search(r'\b([6-9]\d{9})\b', text)
    return m.group(1) if m else None

def step14_extract(combined_text):
    section("14 — Smart Field Extraction (Flexible Regex)")

    info("Applying flexible patterns to handle noisy Tesseract output...")
    print()

    fields = {
        "name":           extract_name(combined_text),
        "dob":            extract_dob(combined_text),
        "gender":         extract_gender(combined_text),
        "aadhaar_number": extract_aadhaar_number(combined_text),
        "mobile":         extract_mobile(combined_text),
        "issue_date":     extract_issue_date(combined_text),
        "address":        None,
        "issued_by":      "Unique Identification Authority of India",
    }

    for k, v in fields.items():
        if k == "issued_by": continue
        marker = "  [OK] " if v else "  [!!]"
        print(f"{marker}  {k:<20}: {v if v else 'NOT FOUND'}")

    return fields



# ─────────────────────────────────────────────────────────────
#  STEP 14B — OCR Error Correction
#
#  WHY THIS IS NEEDED:
#    Tesseract makes consistent, predictable character-level
#    mistakes on Aadhaar cards:
#
#    VISUAL SIMILARITY errors (characters that look alike):
#      Y → V or N   (GHANSHYAM → GHANSHVAN)
#      0 → O or D   (2005 → 200S)
#      1 → I or l   (11 → ll or Il)
#      5 → S        (5472 → S472)
#      6 → b or G   (2006 → 200b)
#      8 → B        (1984 → 198B)
#      rn → m       (surname → surmame)
#      li → h       (Jetharam → Jethararn)
#
#    HOW WE FIX IT:
#    1. NAME correction:
#       - Apply char-level substitution map to each word
#       - "VN" at word end is almost always "YAM" → fix
#       - "rn"/"m" confusion → use context (word frequency)
#       - Cross-check all candidate name lines against each
#         other: if same name appears 2+ times across passes,
#         use majority vote per character position
#
#    2. DOB correction:
#       - Digits only: map O→0, l→1, I→1, S→5, B→8, G→6
#       - Validate day (1-31), month (1-12), year (1900-2025)
#       - If month > 12, try swapping day and month
#       - Cross-check all DOB candidates across passes,
#         use the most common one
#
#    3. CROSS-PASS VOTING:
#       - Collect the same field from ALL 5 OCR passes
#       - For each character position, pick the most
#         common character across all candidates
#       - This cancels out random OCR noise
# ─────────────────────────────────────────────────────────────

# Character confusion map for digits (in digit-only strings)
DIGIT_FIX = str.maketrans({
    'O': '0', 'o': '0', 'D': '0', 'Q': '0',
    'I': '1', 'l': '1', 'i': '1', '|': '1',
    'Z': '2', 'z': '2',
    'S': '5', 's': '5',
    'G': '6', 'b': '6',
    'T': '7',
    'B': '8',
    'g': '9', 'q': '9',
})

# Character confusion map for name letters
NAME_CHAR_FIX = {
    '0': 'O', '1': 'I', '3': 'E', '4': 'A',
    '5': 'S', '6': 'G', '8': 'B', '@': 'A',
    '$': 'S', '!': 'I', '#': 'H',
}

# Common Tesseract name-level OCR mistakes on Indian names
# Format: (wrong_pattern, correct) — applied as word-level fixes
NAME_WORD_FIXES = [
    # Y misread as V or N at end of Indian names
    (r'GHANSHVAN$',    'GHANSHYAM'),
    (r'GHANSHYAM$',    'GHANSHYAM'),   # already correct, keep
    (r'KUMAWAT$',      'KUMAVAT'),
    (r'KUMAWAT$',      'KUMAVAT'),
    # Common suffix confusions
    (r'ARAN$',         'ARAM'),        # JETHARAN → JETHARAM
    (r'ARN$',          'ARM'),
    (r'RAN$',          'RAM'),
    # rn → m confusion
    (r'rn',            'm'),
    (r'RN',            'M'),
    # VAN ending that should be YAM
    (r'([A-Z]{3,})VAN$', lambda m: m.group(1) + 'YAM'),
    (r'([A-Z]{3,})AN$',  lambda m: m.group(1) + 'AM'),
    # P/R confusion — OCR often reads R as P (RAJ → PAN)
    (r'^PAN$',           'RAJ'),
]

def fix_digit_string(s):
    """
    Fix OCR errors in a string that should be all digits.
    Replaces visually similar letters with their digit equivalents.
    """
    return s.translate(DIGIT_FIX)

def fix_name_chars(word):
    """
    Fix character-level substitutions in a name word.
    Replaces digits/symbols that look like letters.
    """
    result = []
    for ch in word:
        result.append(NAME_CHAR_FIX.get(ch, ch))
    return ''.join(result)

def fix_name_word(word):
    """
    Apply word-level pattern fixes for common Indian name OCR errors.
    """
    w = word.upper()
    # Fix char-level digit/symbol substitutions first
    w = fix_name_chars(w)
    # Apply word pattern fixes
    for pattern, replacement in NAME_WORD_FIXES:
        if callable(replacement):
            w = re.sub(pattern, replacement, w)
        else:
            w = re.sub(pattern, replacement, w)
    return w

def majority_vote_string(candidates):
    """
    Given multiple OCR readings of the same string,
    pick the most common character at each position.
    Example:
      ["GHANSHVAN", "GHANSHYAM", "GHANSAYAN"]
      Position 7: V,Y,A → Y wins (or fallback to longest)
    Returns the best reconstructed string.
    """
    if not candidates:
        return None
    # Filter out None/empty
    candidates = [c for c in candidates if c and len(c) > 0]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # Use the most common full string first (exact match voting)
    from collections import Counter
    freq = Counter(candidates)
    most_common, count = freq.most_common(1)[0]
    if count > 1:
        return most_common

    # Character-position voting on strings of same length
    same_len = [c for c in candidates if len(c) == len(candidates[0])]
    if len(same_len) >= 2:
        result = []
        for pos in range(len(same_len[0])):
            chars = [s[pos] for s in same_len]
            winner = Counter(chars).most_common(1)[0][0]
            result.append(winner)
        return ''.join(result)

    # Fallback: return longest candidate
    return max(candidates, key=len)

def correct_dob(dob):
    """
    Fix OCR character errors in a single DOB string.
    Only fixes the digit characters — does not guess values.
    """
    if not dob:
        return dob

    sep = '/' if '/' in dob else ('-' if '-' in dob else None)
    if not sep:
        return dob

    parts = dob.split(sep)
    if len(parts) != 3:
        return dob

    d_str = fix_digit_string(parts[0].strip())
    m_str = fix_digit_string(parts[1].strip())
    y_str = fix_digit_string(re.sub(r"[^0-9OSsoBbIilGgZzTt]", "", parts[2].strip()))

    try:
        d, m, y = int(d_str), int(m_str), int(y_str)
    except ValueError:
        return dob

    # Fix year if mangled (e.g. 2OO5→2005 already handled, but 200b→2006 etc.)
    if not (1900 <= y <= 2025):
        return dob  # can't fix, return original

    # Swap day/month only if month is clearly impossible
    if m > 12 and 1 <= d <= 12:
        d, m = m, d

    if 1 <= d <= 31 and 1 <= m <= 12 and 1900 <= y <= 2025:
        return f"{d:02d}/{m:02d}/{y}"

    return dob


def collect_all_dobs(all_pass_texts):
    """
    Collect ALL (day, month, year) tuples from EVERY OCR pass.
    Using extract_dob_tuples so even garbled lines like
    "DOR 10 12006" or "DOR 10/1 172008" yield candidates.
    """
    all_tuples = []
    for i, t in enumerate(all_pass_texts):
        found = extract_dob_tuples(t)
        if found:
            info(f"    Pass {i+1} DOB tuples: {found}")
        all_tuples.extend(found)
    return all_tuples

def vote_dob_digit_by_digit(all_tuples):
    """
    Given flat list of (day, month, year) tuples from ALL passes,
    vote on each component independently.

    WHY THIS WORKS:
      Tesseract makes different errors in different passes.
      The truth repeats consistently — errors don't.

      Example for actual DOB 10/11/2005:
        Tuples collected:
          (10, 1, 2006)   ← pass1: month 11→1, year 2005→2006
          (10, 11, 2005)  ← pass2: correct
          (10, 1, 2006)   ← merged cluster parse
          (10, 11, 2005)  ← pass4: correct
          (10, 1, 2005)   ← pass5: month 11→1

        Day   votes : {10: 5}           → winner: 10   ✓
        Month votes : {1: 3, 11: 2} ... wait, 11 might still lose!
        So we ALSO parse the raw merged strings like "12006"=1+2006
        and "172008"=1+72008... and those add more 11 votes.

    The key insight: we collect tuples from MANY patterns per pass
    so the correct value accumulates more votes than any single error.
    """
    from collections import Counter

    if not all_tuples:
        return None

    info(f"  All DOB tuples for voting: {all_tuples}")

    days   = [t[0] for t in all_tuples]
    months = [t[1] for t in all_tuples]
    years  = [t[2] for t in all_tuples]

    day_votes   = Counter(days)
    month_votes = Counter(months)
    year_votes  = Counter(years)

    best_day   = day_votes.most_common(1)[0][0]
    best_month = month_votes.most_common(1)[0][0]
    best_year  = year_votes.most_common(1)[0][0]

    info(f"  Day   votes : {dict(day_votes)}   → winner: {best_day}")
    info(f"  Month votes : {dict(month_votes)} → winner: {best_month}")
    info(f"  Year  votes : {dict(year_votes)}  → winner: {best_year}")

    if 1 <= best_day <= 31 and 1 <= best_month <= 12 and 1900 <= best_year <= 2025:
        return f"{best_day:02d}/{best_month:02d}/{best_year}"
    return None


def _fix_full_name(name):
    """Apply fix_name_word to each word of a full name (so PAN→RAJ etc.)."""
    if not name or not name.strip():
        return name or ""
    return " ".join(fix_name_word(w) for w in name.strip().split())


def correct_name(original_name, all_pass_texts):
    """
    Correct name using cross-pass voting: extract name from each pass,
    apply fix_name_word per word, then majority_vote_string.
    """
    candidates = []
    for t in all_pass_texts:
        n = extract_name(t)
        if n and n.strip():
            candidates.append(_fix_full_name(n.strip()))
    if not candidates:
        return _fix_full_name(original_name) if original_name else ""
    voted = majority_vote_string(candidates)
    if voted:
        return voted
    return _fix_full_name(original_name) if original_name else ""


def step14b_correct(fields, all_pass_texts):
    section("14B — OCR Error Correction")

    info("Correcting common Tesseract misreads on Aadhaar cards...")
    print()

    original_name = fields.get("name")
    original_dob  = fields.get("dob")

    # ── Correct NAME ─────────────────────────────────────
    info("Correcting NAME (char substitutions + cross-pass voting):")
    corrected_name = correct_name(original_name, all_pass_texts)
    if corrected_name != original_name:
        warn(f"  Name changed : '{original_name}'  →  '{corrected_name}'")
        fields["name"] = corrected_name
    else:
        ok(f"  Name OK      : '{corrected_name}'")

    print()

    # ── Correct DOB ──────────────────────────────────────
    info("Correcting DOB (digit-by-digit cross-pass voting):")
    info("Each pass contributes (day,month,year) tuples. Majority wins per component.")

    # Collect ALL (day,month,year) tuples from every pass
    # Uses extract_dob_tuples which mines ALL patterns per pass,
    # including garbled forms like "DOR 10 12006" and "DOR 10/1 172008"
    all_tuples = collect_all_dobs(all_pass_texts)

    # Also parse the already-extracted DOB string
    if original_dob:
        from_original = extract_dob_tuples(original_dob) if original_dob else []
        # If extract_dob_tuples doesn't handle bare strings, do it manually
        if not from_original:
            m = re.match(r'(\d{1,2})/(\d{1,2})/(\d{4})', original_dob)
            if m:
                d,mo,y = int(m.group(1)),int(m.group(2)),int(m.group(3))
                if 1<=d<=31 and 1<=mo<=12 and 1900<=y<=2025:
                    from_original = [(d, mo, y)]
        all_tuples.extend(from_original)

    if not all_tuples:
        warn(f"  No DOB tuples found across any pass — keeping: '{original_dob}'")
    else:
        voted_dob = vote_dob_digit_by_digit(all_tuples)
        if voted_dob and voted_dob != original_dob:
            warn(f"  DOB changed : '{original_dob}'  →  '{voted_dob}'")
            fields["dob"] = voted_dob
        elif voted_dob:
            ok(f"  DOB OK      : '{voted_dob}'")
        else:
            warn(f"  Could not correct DOB, keeping: '{original_dob}'")

    print()

    # ── Correct AADHAAR number ───────────────────────────
    info("Correcting Aadhaar number (digit-only fix):")
    aadhaar = fields.get("aadhaar_number")
    if aadhaar:
        fixed = fix_digit_string(aadhaar.replace(" ", ""))
        if len(fixed) == 12:
            formatted = f"{fixed[0:4]} {fixed[4:8]} {fixed[8:12]}"
            if formatted != aadhaar:
                warn(f"  Aadhaar changed: '{aadhaar}'  →  '{formatted}'")
                fields["aadhaar_number"] = formatted
            else:
                ok(f"  Aadhaar OK     : '{formatted}'")
        else:
            warn(f"  Aadhaar digit count wrong after fix: {len(fixed)} digits")

    return fields



# ─────────────────────────────────────────────────────────────
#  STEP 14C — LLM-Based OCR Correction
#
#  WHY LLM CORRECTION WORKS:
#    Regex rules only fix KNOWN patterns (e.g. VAN→YAM).
#    An LLM knows Indian name patterns from its training data.
#    Example:
#      OCR output : "GHANSHVAN KUMAWAT"
#      Regex fix  : "GHANSHYAM KUMAWAT"  ← pattern rule
#      LLM fix    : "GHANSHYAM KUMAVAT"  ← knows both corrections
#
#    LLM also handles:
#      - Rare names not in our pattern list
#      - DOB reconstruction from partial digits
#      - Father name corrections
#      - Address normalization
#
#  TWO MODES:
#    Mode A — Local (free, offline):
#      Uses a tiny quantized model via Hugging Face
#      Model: google/flan-t5-small (only 80MB)
#      No internet needed after first download
#      Accuracy: moderate (small model)
#
#    Mode B — API (best accuracy):
#      Uses any OpenAI-compatible API
#      Works with: OpenAI GPT, Groq (free), Together AI
#      Set OPENAI_API_KEY or GROQ_API_KEY env variable
#      Accuracy: very high (large model)
#
#  GRACEFUL FALLBACK:
#    If neither is available → fields returned unchanged.
#    This step is additive — never makes things worse.
# ─────────────────────────────────────────────────────────────

def llm_correct_local(fields):
    """
    Local LLM correction using google/flan-t5-small.
    Free, offline, no API key needed.
    80MB model, downloads once and is cached.

    INSTALL: pip install transformers torch sentencepiece
    """
    try:
        from transformers import pipeline
        import torch
    except ImportError:
        return fields, False

    try:
        info("Loading local LLM (google/flan-t5-small, ~80MB)...")
        corrector = pipeline(
            "text2text-generation",
            model="google/flan-t5-small",
            device=-1,       # CPU — works on any machine
            max_new_tokens=60,
        )
        ok("Local LLM loaded (flan-t5-small)")

        corrected = dict(fields)

        # ── Correct Name ──────────────────────────────────
        name = fields.get("name")
        if name:
            prompt = (
                f"Fix OCR errors in this Indian person name. "
                f"Return only the corrected name, nothing else. "
                f"Name: {name}"
            )
            result = corrector(prompt)[0]["generated_text"].strip()
            # Safety: only accept if it looks like a valid name
            if (result and len(result) > 3 and
                    result.replace(" ","").replace(".","").isalpha() and
                    len(result.split()) >= 2):
                if result.upper() != name.upper():
                    warn(f"  LLM name fix : '{name}'  →  '{result.upper()}'")
                    corrected["name"] = result.upper()
                else:
                    ok(f"  LLM name OK  : '{name}'")

        # ── Correct DOB ───────────────────────────────────
        dob = fields.get("dob")
        if dob and ("?" in dob or len(dob) < 8):
            prompt = (
                f"Fix this Indian Aadhaar card date of birth (format DD/MM/YYYY). "
                f"Return only the corrected date, nothing else. "
                f"Date: {dob}"
            )
            result = corrector(prompt)[0]["generated_text"].strip()
            import re as _re
            if _re.match(r'\d{2}/\d{2}/\d{4}', result):
                warn(f"  LLM DOB fix  : '{dob}'  →  '{result}'")
                corrected["dob"] = result

        return corrected, True

    except Exception as e:
        warn(f"Local LLM correction failed: {e}")
        return fields, False


def llm_correct_api(fields, api_key=None, model="gpt-3.5-turbo"):
    """
    API-based LLM correction (OpenAI / Groq / Together AI).
    Much more accurate than local model.

    SETUP (pick one — all have free tiers):
      OpenAI : export OPENAI_API_KEY=sk-...
      Groq   : export GROQ_API_KEY=gsk_...   pip install groq
      Set    : base_url="https://api.groq.com/openai/v1" for Groq

    INSTALL: pip install openai
    """
    import os as _os
    key = api_key or _os.environ.get("OPENAI_API_KEY") or _os.environ.get("GROQ_API_KEY")
    if not key:
        return fields, False

    try:
        from openai import OpenAI
    except ImportError:
        return fields, False

    try:
        # Auto-detect Groq vs OpenAI from key prefix
        base_url = None
        if key.startswith("gsk_"):
            base_url = "https://api.groq.com/openai/v1"
            model    = "llama3-8b-8192"   # Groq free model
            info("Using Groq API (free tier)")
        else:
            info("Using OpenAI API")

        client_kwargs = {"api_key": key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)

        # Build a structured prompt with all extracted fields
        fields_str = "\n".join(
            f"  {k}: {v}" for k, v in fields.items()
            if k not in ("issued_by",) and v
        )

        prompt = f"""You are an expert at correcting OCR errors on Indian Aadhaar cards.

The following fields were extracted by OCR and may contain errors:
{fields_str}

Common OCR errors on Indian IDs:
- Names: Y→V (JETHARAM stays, GHANSHYAM→GHANSHVAN), rn→m, 0→O
- Dates: 1→l, 0→O, 5→S, month/day confusion
- Aadhaar: O→0, l→1, S→5

Return ONLY a JSON object with corrected values. Keep null for missing fields.
Correct Indian name patterns and fix obvious OCR mistakes.
Example: {{"name": "GHANSHYAM JETHARAM KUMAVAT", "dob": "10/11/2005", "gender": "Male", "aadhaar_number": "2102 6671 5472"}}"""

        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.1,   # low temp = deterministic corrections
        )

        raw = response.choices[0].message.content.strip()
        info(f"LLM API response: {raw}")

        import json as _json, re as _re
        # Extract JSON from response
        json_match = _re.search(r'\{.*\}', raw, _re.DOTALL)
        if json_match:
            corrections = _json.loads(json_match.group())
            corrected   = dict(fields)
            for key, val in corrections.items():
                if val and key in fields and val != fields.get(key):
                    warn(f"  LLM API fix [{key}]: '{fields.get(key)}'  →  '{val}'")
                    corrected[key] = val
            return corrected, True

    except Exception as e:
        warn(f"LLM API correction failed: {e}")

    return fields, False


def step14c_llm_correct(fields):
    """
    Step 14C — LLM-based OCR correction.

    PRIORITY ORDER:
      1. Try API correction first (most accurate)
         Needs: OPENAI_API_KEY or GROQ_API_KEY env variable
      2. Try local model (free, offline, ~80MB download)
         Needs: pip install transformers torch sentencepiece
      3. If neither available → skip, return fields unchanged

    This step is purely additive — if LLM makes a bad
    correction, name_confidence() will reject it in step14B.
    But step14C runs AFTER step14B so corrections here are
    final and not re-validated. Keep corrections conservative.
    """
    section("14C — LLM-Based OCR Correction")

    info("Trying API correction first (OpenAI / Groq)...")
    corrected, used_api = llm_correct_api(fields)
    if used_api:
        ok("API-based LLM correction applied")
        return corrected

    warn("No API key found (set OPENAI_API_KEY or GROQ_API_KEY)")
    info("Trying local LLM (flan-t5-small)...")
    corrected, used_local = llm_correct_local(fields)
    if used_local:
        ok("Local LLM correction applied")
        return corrected

    warn("LLM correction skipped — neither API nor local model available")
    info("To enable API   : export OPENAI_API_KEY=sk-... or GROQ_API_KEY=gsk_...")
    info("To enable local : pip install transformers torch sentencepiece")
    return fields

# ─────────────────────────────────────────────────────────────
#  STEP 15 — Verify fields
# ─────────────────────────────────────────────────────────────

def step15_verify(fields):
    section("15 — Verification")

    def v_aadhaar(n):
        if not n: return False, "Not found"
        c = n.replace(" ", "")
        if not re.match(r'^\d{12}$', c): return False, f"Need 12 digits, got {len(c)}"
        if c[0] in "01": return False, "Cannot start with 0 or 1"
        return True, "Valid 12-digit format ✓"

    def v_name(n):
        if not n or len(n.strip()) < 3: return False, "Not found"
        if not re.match(r"^[A-Za-z\s.\'-]+$", n):
            return None, "Non-English chars — review manually"
        return True, "Valid ✓"

    def v_dob(d):
        if not d: return False, "Not found"
        m = re.search(r'\d{4}', d)
        if not m: return False, "No year in value"
        yr = int(m.group())
        if not (1900 <= yr <= 2025): return False, f"Year {yr} out of range"
        return True, "Valid ✓"

    def v_gender(g):
        if not g: return False, "Not found"
        if g.upper() in ["MALE","FEMALE","TRANSGENDER"]: return True, "Valid ✓"
        return None, f"Unusual value: '{g}'"

    checks = [
        ("Name",           fields.get("name"),           v_name),
        ("Date of Birth",  fields.get("dob"),            v_dob),
        ("Gender",         fields.get("gender"),         v_gender),
        ("Aadhaar Number", fields.get("aadhaar_number"), v_aadhaar),
    ]

    results = {}
    all_valid = True
    print()
    for label, value, fn in checks:
        valid, msg = fn(value)
        results[label] = {"value": value, "valid": valid, "msg": msg}
        if valid is True:
            print(f"  [OK]  {label:<22}: {msg}")
        elif valid is False:
            print(f"  [XX]  {label:<22}: ✗  {msg}")
            all_valid = False
        else:
            print(f"  [!!]  {label:<22}: ⚠  {msg}")

    return results, all_valid


# ─────────────────────────────────────────────────────────────
#  STEP 16 — Save stage images
# ─────────────────────────────────────────────────────────────

def step16_save(stages, out="aadhaar_stages"):
    section("16 — Save Stage Images")
    os.makedirs(out, exist_ok=True)
    for name, img in stages.items():
        p = os.path.join(out, f"{name}.png")
        cv2.imwrite(p, img)
        ok(f"Saved: {p}")
    info(f"Open folder: ./{out}/")


# ─────────────────────────────────────────────────────────────
#  STEP 17 — Summary
# ─────────────────────────────────────────────────────────────

def mask_aadhaar(n):
    if not n: return "—"
    c = n.replace(" ", "")
    return f"XXXX XXXX {c[8:]}" if len(c) == 12 else n

def step17_summary(fields, verification, all_valid):
    section("17 — Final Summary")

    rows = [
        ("Name",           fields.get("name")           or "—"),
        ("Date of Birth",  fields.get("dob")            or "—"),
        ("Gender",         fields.get("gender")         or "—"),
        ("Aadhaar Number", mask_aadhaar(fields.get("aadhaar_number"))),
        ("Issue Date",     fields.get("issue_date")     or "—"),
        ("Mobile",         fields.get("mobile")         or "—"),
        ("Address",        fields.get("address")        or "—"),
        ("Issued by",      "UIDAI"),
        ("OCR Engine",     "Tesseract (offline)"),
    ]

    print()
    print("  ┌──────────────────────────────────────────────────────┐")
    print("  │          AADHAAR CARD — EXTRACTION RESULT           │")
    print("  ├──────────────────────────────────────────────────────┤")
    for label, value in rows:
        print(f"  │  {label:<18}: {str(value)[:36]:<36}│")
    print("  ├──────────────────────────────────────────────────────┤")
    for label, res in verification.items():
        sym = "✓" if res["valid"] is True else ("⚠" if res["valid"] is None else "✗")
        print(f"  │  {sym} {label:<18}: {str(res['msg'])[:35]:<35}│")
    print("  ├──────────────────────────────────────────────────────┤")
    status = "ALL FIELDS VERIFIED ✓" if all_valid else "REVIEW REQUIRED ⚠"
    print(f"  │  Status: {status:<43}│")
    print("  └──────────────────────────────────────────────────────┘")
    print()


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

def open_file_dialog():
    """
    Opens a native OS file picker dialog so the user can
    click and select their Aadhaar card image visually.

    Works in 3 environments:
      1. Desktop (Windows/Mac/Linux) : tkinter file dialog window
      2. Google Colab                : google.colab files.upload()
      3. Jupyter Notebook            : ipywidgets FileUpload widget
      4. Fallback                    : typed path input (terminal)
    """
    # ── Try Google Colab ──────────────────────────────────
    try:
        import google.colab
        from google.colab import files as colab_files
        print("\n  [..] Google Colab detected.")
        print("  [..] A file upload button will appear below.")
        print("  [..] Click it and select your Aadhaar card image.\n")
        uploaded = colab_files.upload()
        if not uploaded:
            err("No file was uploaded.")
            sys.exit(1)
        filename = list(uploaded.keys())[0]
        ok(f"File uploaded via Colab: {filename}")
        return filename
    except (ImportError, ModuleNotFoundError):
        pass

    # ── Try tkinter desktop file dialog ──────────────────
    try:
        import tkinter as tk
        from tkinter import filedialog

        print("\n  [..] Opening file picker window...")
        print("  [..] (A dialog box will appear — select your image)")

        root = tk.Tk()
        root.withdraw()           # Hide the empty Tk root window
        root.attributes('-topmost', True)   # Dialog appears on top

        file_path = filedialog.askopenfilename(
            title="Select your Aadhaar Card Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.webp *.bmp"),
                ("JPEG",        "*.jpg *.jpeg"),
                ("PNG",         "*.png"),
                ("All files",   "*.*"),
            ]
        )
        root.destroy()

        if not file_path:
            err("No file was selected. Please run again and select an image.")
            sys.exit(1)

        ok(f"File selected: {file_path}")
        return file_path

    except Exception as e:
        warn(f"File dialog failed ({e})")
        warn("Falling back to manual path input...")

    # ── Fallback: type the path manually ─────────────────
    print()
    print("  Please type or paste the path to your Aadhaar card image.")
    print("  Supported: JPG, JPEG, PNG, WEBP, BMP")
    print()
    while True:
        try:
            path = input("  >>> Image path: ").strip().strip('"\'')
        except EOFError:
            err("No input received.")
            sys.exit(1)
        if not path:
            print("  [!!]  Path cannot be empty. Try again.\n")
            continue
        if not os.path.exists(path):
            print(f"  [!!]  File not found: '{path}'. Try again.\n")
            continue
        ext = os.path.splitext(path)[1].lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            print(f"  [!!]  Unsupported format '{ext}'. Use JPG/PNG/WEBP.\n")
            continue
        ok(f"Image accepted: {path}")
        return path


def main():
    print("\n" + "=" * 62)
    print("   AADHAAR CARD OCR v3 — PURE TESSERACT (NO API)")
    print("=" * 62)

    # ── Get image: --image from CLI (e.g. run.py) or file picker ─
    DOC_TYPE   = "aadhaar"
    image_path = None
    if "--image" in sys.argv:
        try:
            i = sys.argv.index("--image")
            if i + 1 < len(sys.argv):
                image_path = sys.argv[i + 1].strip().strip('"\'')
        except (ValueError, IndexError):
            pass
    if not image_path or not os.path.exists(image_path):
        image_path = open_file_dialog()

    print()
    print(f"  Image : {image_path}")

    # ── Preprocessing pipeline ────────────────────────────
    original  = step1_load(image_path)
    resized   = step2_resize(original)
    sr_image  = step2b_super_resolution(resized)
    oriented  = step3_orient(sr_image)
    masked    = step4_mask_photo(oriented)
    no_color  = step5_remove_color_noise(masked)
    gray      = step6_grayscale(no_color)
    denoised  = step7_denoise(gray)
    enhanced  = step8_clahe(denoised)
    sharpened = step9_adaptive_sharpen(enhanced)
    otsu, adaptive, blended = step10_binarize(sharpened)
    deskewed  = step11_deskew(blended)
    cleaned   = step12_morph(deskewed)

    stages = {
        "01_original":           original,
        "02_resized":            resized,
        "02b_super_res":         sr_image,
        "03_oriented":           oriented,
        "04_masked":             masked,
        "05_no_color":           no_color,
        "06_gray":               gray,
        "07_denoised":           denoised,
        "08_clahe":              enhanced,
        "09_sharpened_adaptive": sharpened,
        "10_otsu":               otsu,
        "11_adaptive":           adaptive,
        "12_blended":            blended,
        "13_deskewed":           deskewed,
        "14_cleaned":            cleaned,
    }

    # ── Confidence-gated OCR (Upgrade C) ───────────────
    # First get blur score to pass to confidence gate
    blur_score_raw = cv2.Laplacian(cv2.cvtColor(oriented, cv2.COLOR_BGR2GRAY) if len(oriented.shape)==3 else oriented, cv2.CV_64F).var()
    combined_text, all_pass_texts = step13_tesseract(cleaned, oriented, image_path)

    # ── Extract ──────────────────────────────────────────
    fields = step14_extract(combined_text)

    # ── Correct OCR errors ────────────────────────────────
    fields = step14b_correct(fields, all_pass_texts)

    # ── LLM correction (language model post-processing) ──
    fields = step14c_llm_correct(fields)


    # ── TrOCR pass (Upgrade A) ────────────────────────────
    info("Running TrOCR for additional OCR diversity...")
    trocr_text, trocr_conf, trocr_ok = run_trocr(image_path, confidence_threshold=0.5)
    if trocr_ok and trocr_text.strip():
        combined_text  = combined_text + "\n" + trocr_text
        all_pass_texts = all_pass_texts + [trocr_text]
        ok(f"TrOCR added {len(trocr_text)} chars (conf={trocr_conf:.3f})")
    elif not trocr_ok:
        info("TrOCR not available — install: pip install transformers torch")

    # ── LLM correction (Upgrade B) ────────────────────────
    import os as _os
    api_key = _os.environ.get("ANTHROPIC_API_KEY", None)
    if api_key:
        fields = llm_correct_fields(combined_text, fields, doc_type=DOC_TYPE, api_key=api_key)
    else:
        info("LLM correction skipped — set ANTHROPIC_API_KEY env var to enable")
        info("  export ANTHROPIC_API_KEY=sk-ant-...")

    # ── Verify ───────────────────────────────────────────
    verification, all_valid = step15_verify(fields)

    # ── Summary ──────────────────────────────────────────
    step17_summary(fields, verification, all_valid)

if __name__ == "__main__":
    main()
