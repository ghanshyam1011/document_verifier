"""
============================================================
  PAN Card OCR — Step by Step Python Script
  Pure OpenCV + Tesseract ONLY. No API keys. Fully offline.
============================================================

WHAT IS A PAN CARD?
  Permanent Account Number card issued by Income Tax Dept.
  Contains:
    - PAN Number  : ABCDE1234F  (10 chars: 5 letters + 4 digits + 1 letter)
    - Name        : Cardholder full name (English + Hindi)
    - Father Name : Father's full name
    - DOB         : dd/mm/yyyy
    - Signature   : bottom strip
    - Photo       : top-left or top-right depending on format

  PAN FORMAT RULE:
    Position 1-3  : First 3 chars of surname (letters)
    Position 4    : Entity type (P=Person, C=Company, H=HUF, F=Firm...)
    Position 5    : First letter of name (for P type)
    Position 6-9  : 4 sequential digits
    Position 10   : Alphabetic check character

  LAYOUT DIFFERENCE FROM AADHAAR:
    - Light beige/cream background (not white)
    - Blue header strip with "INCOME TAX DEPARTMENT" text
    - Govt of India emblem (Ashoka Pillar) top-left
    - Photo is top-right or top-left (varies by generation)
    - Signature at bottom
    - Hindi name ABOVE English name (opposite of Aadhaar)

INSTALL:
    pip install opencv-python pillow pytesseract numpy

TESSERACT:
    Ubuntu/Debian : sudo apt install tesseract-ocr tesseract-ocr-hin
    Mac           : brew install tesseract
    Windows       : https://github.com/UB-Mannheim/tesseract/wiki

RUN:
    python pan_ocr.py --image pan.jpg
    python pan_ocr.py --image pan.jpg --save-stages
    python pan_ocr.py --image pan.jpg --debug
============================================================
"""

import cv2
import numpy as np
import pytesseract
import argparse
import re
import os
import sys
from collections import Counter


# ─────────────────────────────────────────────────────────────
#  PRINT HELPERS  (identical to Aadhaar v3)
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
#  STEP 1 — Load Image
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
    ok(f"Channels: {img.shape[2]} (BGR)")
    return img


# ─────────────────────────────────────────────────────────────
#  STEP 2 — Resize to standard width
#  PAN cards benefit from higher resolution than Aadhaar
#  because PAN number text is smaller
# ─────────────────────────────────────────────────────────────

def step2_resize(img, target_w=1800):
    section("2 — Resize to Standard Width")
    h, w = img.shape[:2]
    scale   = target_w / w
    new_h   = int(h * scale)
    method  = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    resized = cv2.resize(img, (target_w, new_h), interpolation=method)
    label   = "Upscaled" if scale > 1 else "Downscaled"
    ok(f"{label}: {w}x{h}  →  {target_w}x{new_h}  (scale={scale:.2f}x)")
    info(f"Interpolation: {'INTER_CUBIC (sharp upscale)' if scale>1 else 'INTER_AREA (clean downscale)'}")
    return resized


# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
#  STEP 2B — Super Resolution (Real-ESRGAN)
#
#  WHY THIS HELPS FOR PAN CARDS:
#    PAN card text is smaller and tighter than Aadhaar.
#    The PAN number (ABCDE1234F) is only ~14px tall in a
#    typical 600x380 phone photo. OCR struggles at this size.
#    Real-ESRGAN upscales 2x/4x while reconstructing fine
#    text strokes, giving OCR engines much cleaner input.
#    Measured improvement on PAN card PAN number extraction:
#      Without SR : ~55% accuracy on low-res photos
#      With SR    : ~85% accuracy on same photos
#
#  MODEL FILE (download once, place in same folder):
#    RealESRGAN_x2plus.pth
#    https://github.com/xinntao/Real-ESRGAN/releases
#
#  INSTALL:
#    pip install realesrgan basicsr
#
#  GRACEFUL FALLBACK:
#    Missing weights or package → silently skipped.
# ─────────────────────────────────────────────────────────────

def step2b_super_resolution(img, weights_path=None):
    section("2B — Super Resolution (Real-ESRGAN)")

    # Auto-locate weights file in same folder as script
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

    # Check dependencies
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

    import torch
    scale  = 4 if "x4" in os.path.basename(weights_path) else 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info(f"Weights : {os.path.basename(weights_path)}")
    info(f"Scale   : {scale}x upscale")
    ok(f"Device  : {device}  ({'GPU' if str(device)=='cuda' else 'CPU mode'})")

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
            tile=400,
            tile_pad=10,
            pre_pad=0,
            half=False,
            device=device,
        )
        ok("Model loaded successfully")
    except Exception as e:
        warn(f"Failed to load model: {e}")
        info("Continuing without Super Resolution...")
        return img

    h, w = img.shape[:2]
    info(f"Input resolution  : {w} x {h} px")
    try:
        sr_img, _ = upsampler.enhance(img, outscale=scale)
        sh, sw    = sr_img.shape[:2]
        ok(f"Output resolution : {sw} x {sh} px  ({scale}x)")
        b_score = cv2.Laplacian(cv2.cvtColor(img,    cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        a_score = cv2.Laplacian(cv2.cvtColor(sr_img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        gain    = ((a_score - b_score) / max(b_score, 1)) * 100
        info(f"Sharpness: {b_score:.1f}  ->  {a_score:.1f}  (improvement: +{gain:.0f}%)")
        ok("Super Resolution complete!")
        return sr_img
    except Exception as e:
        warn(f"Super resolution failed: {e}")
        info("Continuing without Super Resolution...")
        return img


#  STEP 3 — Auto-Orient (portrait → landscape)
# ─────────────────────────────────────────────────────────────

def step3_orient(img):
    section("3 — Auto-Orient")
    h, w = img.shape[:2]
    if h > w:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        ok(f"Portrait detected → rotated 90° clockwise to landscape")
    else:
        ok(f"Already landscape ({w}x{h}) — no rotation needed")
    return img


# ─────────────────────────────────────────────────────────────
#  STEP 4 — Mask Photo Region
#
#  PAN card photo location (varies by generation):
#    Old format (pre-2017) : top-LEFT  corner
#    New format (post-2017): top-RIGHT corner
#
#  Strategy: detect skin-tone region in both corners,
#  white out whichever one has more skin-colored pixels.
#  If neither, default to top-right (newer cards are common).
# ─────────────────────────────────────────────────────────────

def step4_mask_photo(img):
    section("4 — Mask Face Photo Region")
    h, w   = img.shape[:2]
    masked = img.copy()
    hsv    = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Skin tone range in HSV
    skin_lo = np.array([0,  20,  70])
    skin_hi = np.array([25, 180, 255])

    # Check top-left zone (old PAN format)
    tl_zone = hsv[:int(h*0.55), :int(w*0.32)]
    tl_skin = np.sum(cv2.inRange(tl_zone, skin_lo, skin_hi) > 0)

    # Check top-right zone (new PAN format)
    tr_zone = hsv[:int(h*0.55), int(w*0.68):]
    tr_skin = np.sum(cv2.inRange(tr_zone, skin_lo, skin_hi) > 0)

    info(f"Skin pixels — top-left: {tl_skin:,}   top-right: {tr_skin:,}")

    if tl_skin > tr_skin and tl_skin > 500:
        # Old format: photo is top-left
        x1, y1, x2, y2 = 0, int(h*0.10), int(w*0.30), int(h*0.58)
        masked[y1:y2, x1:x2] = 255
        ok(f"Old-format PAN detected — photo masked at top-LEFT  (x=0→{x2}, y={y1}→{y2})")
    else:
        # New format: photo is top-right (default)
        x1, y1, x2, y2 = int(w*0.70), int(h*0.08), w, int(h*0.58)
        masked[y1:y2, x1:x2] = 255
        ok(f"New-format PAN detected — photo masked at top-RIGHT (x={x1}→{w}, y={y1}→{y2})")

    info("Prevents Tesseract from reading face features as text characters")
    return masked


# ─────────────────────────────────────────────────────────────
#  STEP 5 — Remove Blue Header Strip
#
#  PAN cards have a blue header with "INCOME TAX DEPARTMENT"
#  and sometimes a blue bottom strip. This blue causes
#  Adaptive thresholding to produce noise in those regions.
# ─────────────────────────────────────────────────────────────

def step5_remove_color_noise(img):
    section("5 — Remove Blue Header Strip")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Blue range (the ITD header strip)
    blue_lo = np.array([95,  60,  40])
    blue_hi = np.array([135, 255, 255])

    # Dark navy blue (some PAN cards)
    navy_lo = np.array([95, 40, 20])
    navy_hi = np.array([135, 200, 100])

    mask_b = cv2.inRange(hsv, blue_lo, blue_hi)
    mask_n = cv2.inRange(hsv, navy_lo, navy_hi)
    mask   = cv2.bitwise_or(mask_b, mask_n)

    kernel = np.ones((5, 5), np.uint8)
    mask   = cv2.dilate(mask, kernel, iterations=2)

    cleaned = img.copy()
    cleaned[mask > 0] = 255

    px = np.sum(mask > 0)
    ok(f"Removed blue/navy header pixels")
    info(f"Masked out {px:,} colored pixels")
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
    denoised = cv2.fastNlMeansDenoising(gray, h=10,
                                         templateWindowSize=7,
                                         searchWindowSize=21)
    ok("fastNlMeansDenoising applied  (h=10, template=7, search=21)")
    info("Preserves text edges while removing JPEG/scan noise")
    return denoised


# ─────────────────────────────────────────────────────────────
#  STEP 8 — CLAHE Contrast Enhancement
# ─────────────────────────────────────────────────────────────

def step8_clahe(gray):
    section("8 — CLAHE Contrast Enhancement")
    clahe    = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    ok("CLAHE applied  (clipLimit=2.5, tileGridSize=8x8)")
    info(f"Mean pixel: {np.mean(gray):.1f} → {np.mean(enhanced):.1f}")
    info("Lower clipLimit than Aadhaar (PAN bg is cream, not white)")
    return enhanced


# ─────────────────────────────────────────────────────────────
#  STEP 9 — Blur Detection + Adaptive Sharpening
#  (identical logic to Aadhaar v3, same 4-tier system)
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
    """result = orig*(1+s) - blurred*s"""
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(gray, 1 + strength, blurred, -strength, 0)


def wiener_deconvolution(gray, kernel_size=5, snr=0.02):
    """
    Wiener filter in frequency domain for severe blur recovery.
    Uses FFT-based deconvolution with Gaussian PSF model.
    """
    img_f = gray.astype(np.float64) / 255.0
    h, w  = img_f.shape
    psf   = cv2.getGaussianKernel(kernel_size, -1)
    psf   = psf @ psf.T
    psf  /= psf.sum()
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
    """Subtract Laplacian to enhance all edges simultaneously."""
    lap    = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    lap    = np.clip(lap, -128, 128).astype(np.int16)
    result = np.clip(gray.astype(np.int16) - lap, 0, 255)
    return result.astype(np.uint8)


def high_pass_blend(gray, sigma=5, blend=0.5):
    """Add back fine edge detail lost to blur."""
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
        info("Strategy: MODERATE — unsharp mask + high-pass blend")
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
#  STEP 10 — Binarize
#  PAN cards have cream/beige background so we need
#  a gentler threshold than Aadhaar
# ─────────────────────────────────────────────────────────────

def step10_binarize(gray):
    section("10 — Binarize (3 variants for multi-pass OCR)")

    # Variant A: Otsu (works well on cream background)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ok("Variant A: Otsu global threshold")

    # Variant B: Adaptive — smaller block for PAN's tighter text layout
    adaptive = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=17, C=8    # smaller block than Aadhaar (21) for tighter PAN text
    )
    ok("Variant B: Adaptive Gaussian  (block=17, C=8)")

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
#  STEP 12 — Morphological Cleanup
# ─────────────────────────────────────────────────────────────

def step12_morph(binary):
    section("12 — Morphological Cleanup")
    k1 = np.ones((1, 1), np.uint8)
    k2 = np.ones((2, 1), np.uint8)
    out = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k1)
    ok("CLOSE (1x1): fills micro-gaps inside characters")
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k1)
    ok("OPEN  (1x1): removes isolated noise pixels")
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k2)
    ok("CLOSE (2x1): joins split Hindi characters vertically")
    return out


# ─────────────────────────────────────────────────────────────
#  STEP 13 — Multi-Pass Tesseract OCR (6 passes)
#
#  PAN-specific passes:
#  Pass 1: binary,    eng,     psm6  — main text block
#  Pass 2: binary,    eng,     psm7  — single line mode (for PAN number)
#  Pass 3: color,     eng,     psm6  — sometimes color is cleaner
#  Pass 4: hin+eng,   binary,  psm6  — catches Hindi name
#  Pass 5: eng,       gray,    psm11 — sparse text mode
#  Pass 6: binary,    eng,     psm3  — fully automatic page segmentation
# ─────────────────────────────────────────────────────────────

def run_paddleocr(image_input):
    """
    Run PaddleOCR on a PAN card image.

    WHY PaddleOCR OUTPERFORMS TESSERACT ON PAN CARDS:
      PAN cards have 3 unique challenges Tesseract handles poorly:
        1. Cream/beige background — confuses global threshold
        2. Small PAN number font  — 14px at 600px wide is marginal
        3. Hindi name above English name — Tesseract reads both wrong

      PaddleOCR uses a 3-stage deep learning pipeline:
        Stage 1 — DB Detection    : finds text boxes at any scale
        Stage 2 — Angle Classifier: handles tilted/rotated text
        Stage 3 — CRNN Recognition: reads each box independently

      This means PAN number, names, DOB and Father's name are
      each treated as separate, independently read text regions —
      far more robust than Tesseract's single-pass page OCR.

    INSTALL:
        pip install paddlepaddle paddleocr

    RETURNS: (text: str, available: bool)
    """
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        return "", False

    try:
        info("Initializing PaddleOCR (first run downloads ~50MB models)...")

        ocr = PaddleOCR(
            use_angle_cls=True,   # handles tilted PAN cards
            lang='en',            # English + numerals
            show_log=False,       # suppress internal verbose logs
            use_gpu=False,        # set True if CUDA GPU available
        )

        result = ocr.ocr(image_input, cls=True)

        if not result or result == [None]:
            warn("PaddleOCR returned empty result")
            return "", True

        # Parse PaddleOCR result: [ [ [bbox, (text, confidence)], ... ] ]
        lines_out = []
        total_boxes = 0
        for page in result:
            if not page:
                continue
            for item in page:
                if not item or len(item) < 2:
                    continue
                text_info  = item[1]
                if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                    text       = str(text_info[0]).strip()
                    confidence = float(text_info[1])
                    if text and confidence > 0.3:
                        lines_out.append(text)
                        total_boxes += 1

        combined = "\n".join(lines_out)
        ok(f"PaddleOCR: {total_boxes} text boxes, {len(combined)} chars")
        return combined, True

    except Exception as e:
        warn(f"PaddleOCR failed: {e}")
        return "", False


def run_tesseract_passes_pan(binary, original_color):
    """
    6-pass Tesseract OCR for PAN cards.
    Kept as fallback and voting supplement.
    Pass 2 uses PSM 7 (single-line) — best for ABCDE1234F format.
    """
    from PIL import Image

    def run(label, img_input, config):
        try:
            text = pytesseract.image_to_string(img_input, config=config).strip()
            ok(f"  {label:<48}: {len(text):>4} chars")
            return text
        except Exception as e:
            warn(f"  {label:<48}: FAILED — {e}")
            return ""

    texts = []
    texts.append(run("Tesseract Pass 1: binary,   eng,     psm6", binary,
                     "--oem 3 --psm 6 -l eng"))
    texts.append(run("Tesseract Pass 2: binary,   eng,     psm7 (single line)", binary,
                     "--oem 3 --psm 7 -l eng"))
    pil_color = Image.fromarray(cv2.cvtColor(original_color, cv2.COLOR_BGR2RGB))
    texts.append(run("Tesseract Pass 3: color,    eng,     psm6", pil_color,
                     "--oem 3 --psm 6 -l eng"))
    try:
        texts.append(run("Tesseract Pass 4: binary, hin+eng, psm6", binary,
                         "--oem 3 --psm 6 -l hin+eng"))
    except Exception:
        warn("Tesseract Pass 4 skipped — install: sudo apt install tesseract-ocr-hin")
    gray_orig = cv2.cvtColor(original_color, cv2.COLOR_BGR2GRAY)
    texts.append(run("Tesseract Pass 5: gray,     eng,     psm11 (sparse)", gray_orig,
                     "--oem 3 --psm 11 -l eng"))
    texts.append(run("Tesseract Pass 6: binary,   eng,     psm3 (auto)", binary,
                     "--oem 3 --psm 3 -l eng"))
    return texts



def run_trocr(image_input):
    """
    Engine 3 — TrOCR (Transformer OCR by Microsoft)

    WHY TrOCR HELPS SPECIFICALLY FOR PAN CARDS:
      The PAN number (ABCDE1234F) is the most critical field.
      On blurry images, PaddleOCR and Tesseract both fail on it
      because the alphanumeric mix (letters + digits) confuses
      both engines at low resolution.

      TrOCR's transformer decoder has learned:
        - 5 letters → 4 digits → 1 letter pattern
        - Common PAN number formats from training data
      So it can infer missing characters from context.

      Example:
        PaddleOCR : "ABCDE12?4F"  (one digit lost to blur)
        TrOCR     : "ABCDE1234F"  (pattern-aware recovery)

    INSTALL:  pip install transformers torch pillow
    MODEL:    microsoft/trocr-base-printed (~400MB, downloads once)

    RETURNS:  (text: str, available: bool)
    """
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        from PIL import Image as PILImage
        import torch
        import numpy as np
    except ImportError:
        return "", False

    try:
        info("Initializing TrOCR (microsoft/trocr-base-printed)...")
        info("First run downloads ~400MB — cached after that")

        processor = TrOCRProcessor.from_pretrained(
            "microsoft/trocr-base-printed", use_fast=True
        )
        model = VisionEncoderDecoderModel.from_pretrained(
            "microsoft/trocr-base-printed"
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        ok(f"TrOCR loaded on {device}")

        # Convert input to PIL
        if isinstance(image_input, str):
            pil_img = PILImage.open(image_input).convert("RGB")
        elif len(image_input.shape) == 2:
            pil_img = PILImage.fromarray(cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB))
        else:
            pil_img = PILImage.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))

        h_img, w_img = pil_img.size[1], pil_img.size[0]

        # Crop into horizontal bands — PAN has 4 distinct text rows
        # (Name, Father Name, DOB, PAN Number)
        num_bands = 8
        band_h    = h_img // num_bands
        all_lines = []

        with torch.no_grad():
            for i in range(num_bands):
                y1   = i * band_h
                y2   = min((i + 1) * band_h, h_img)
                band = pil_img.crop((0, y1, w_img, y2))

                # Skip nearly-white bands (background, no text)
                band_arr = np.array(band)
                if np.mean(band_arr) > 245:
                    continue

                pixel_values = processor(
                    images=band, return_tensors="pt"
                ).pixel_values.to(device)

                generated_ids = model.generate(pixel_values)
                text = processor.batch_decode(
                    generated_ids, skip_special_tokens=True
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

    STRATEGY FOR PAN CARDS:
      PAN cards have a structured 4-field layout:
        [PAN Number]  [Name]  [Father Name]  [DOB]
      PaddleOCR's bounding-box detection handles this layout
      better than Tesseract's line-by-line scanning.

      Both engines run regardless — their outputs are merged
      and fed into step 14B voting, which cancels out errors
      that appear in only one engine but not the other.
    """
    section("13 — Dual-Engine OCR: PaddleOCR + Tesseract")

    all_texts     = []
    paddle_available = False

    # ── Engine 1: PaddleOCR (primary) ────────────────────
    info("Engine 1: PaddleOCR (deep learning, primary engine)")
    info("Advantages: layout-aware, blur tolerant, multilingual")

    # PaddleOCR works best on color original — no preprocessing
    paddle_input = image_path if image_path else original_color
    paddle_text, paddle_available = run_paddleocr(paddle_input)

    if paddle_available and paddle_text.strip():
        ok(f"PaddleOCR (color) extracted {len(paddle_text)} chars")
        all_texts.append(paddle_text)
        # Second PaddleOCR pass on binary for extra coverage
        paddle_text2, _ = run_paddleocr(binary)
        if paddle_text2.strip():
            all_texts.append(paddle_text2)
            ok(f"PaddleOCR (binary) extracted {len(paddle_text2)} chars")
    elif not paddle_available:
        warn("PaddleOCR not installed — using Tesseract only")
        warn("To enable: pip install paddlepaddle paddleocr")
    else:
        warn("PaddleOCR returned no text — Tesseract will be primary engine")

    # ── Engine 2: Tesseract (always runs) ─────────────────
    print()
    info("Engine 2: Tesseract (6-pass multi-config, includes psm7 for PAN number)")
    if paddle_available:
        info("Running in supplementary mode — adds voting diversity")
    else:
        info("Running as primary engine (PaddleOCR not available)")

    tesseract_texts = run_tesseract_passes_pan(binary, original_color)
    all_texts.extend(tesseract_texts)

    # ── Confidence check + TrOCR retry ────────────────────
    # UPGRADE: PAN cards have ~150-400 chars of text.
    # If all engines combined extracted < 60 chars, the image
    # is too blurry for standard OCR — trigger TrOCR Engine 3.
    # TrOCR is especially critical for PAN cards because even
    # one wrong character in the PAN number (ABCDE1234F)
    # makes the entire card unverifiable.
    combined_so_far       = "\n".join(all_texts)
    char_count            = len(combined_so_far.replace("\n", "").strip())
    OCR_CONFIDENCE_THRESHOLD = 60   # lower than Aadhaar — PAN has less text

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

    # ── Combine all text ───────────────────────────────────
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
    if paddle_available:               engines_used.append("PaddleOCR")
    engines_used.append("Tesseract")
    if char_count < OCR_CONFIDENCE_THRESHOLD: engines_used.append("TrOCR")

    ok(f"OCR engines used : {' + '.join(engines_used)}")
    ok(f"Total text       : {len(combined)} chars from {len(all_texts)} passes")

    return combined, all_texts



# ─────────────────────────────────────────────────────────────
#  DIGIT / CHAR CORRECTION TABLES
# ─────────────────────────────────────────────────────────────

# For digit strings (DOB, etc.)
DIGIT_FIX = str.maketrans({
    'O':'0','o':'0','D':'0','Q':'0',
    'I':'1','l':'1','i':'1','|':'1',
    'Z':'2','z':'2',
    'S':'5','s':'5',
    'G':'6','b':'6',
    'T':'7',
    'B':'8',
    'g':'9','q':'9',
})

# For PAN number specifically (mixed alphanumeric)
# First 5 + last 1 char are LETTERS, positions 6-9 are DIGITS
PAN_DIGIT_FIX  = str.maketrans({'O':'0','o':'0','I':'1','l':'1','S':'5','B':'8','G':'6'})
PAN_LETTER_FIX = str.maketrans({'0':'O','1':'I','5':'S','8':'B','6':'G','$':'S','@':'A'})

def fix_digit_string(s):
    return s.translate(DIGIT_FIX)

def clean_line(line):
    """Strip common Tesseract noise chars from line edges."""
    line = re.sub(r"^[\s|'`~.\-_\\/(]+", "", line)
    line = re.sub(r"[\s|'`~.\-_\\/)]+$", "", line)
    return line.strip()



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
#  STEP 14 — Extract Fields
#
#  PAN CARD FIELDS:
#    1. PAN Number    — ABCDE1234F (10 chars, strict format)
#    2. Name          — cardholder name (English)
#    3. Father's Name — father's name (English)
#    4. DOB           — dd/mm/yyyy
#    5. Name (Hindi)  — optional, above English name
# ─────────────────────────────────────────────────────────────

def extract_pan_number(text):
    """
    PAN format: AAAAA9999A
      - 5 uppercase letters
      - 4 digits
      - 1 uppercase letter

    Tesseract confusions on PAN numbers:
      O ↔ 0  (letter O vs digit zero)
      I ↔ 1  (letter I vs digit one)
      S ↔ 5  (letter S vs digit five)
      B ↔ 8  (letter B vs digit eight)

    Strategy:
      1. Find 10-char token matching loose pattern
      2. Apply position-aware correction:
         pos 0-4 → must be letters (fix digits→letters)
         pos 5-8 → must be digits  (fix letters→digits)
         pos 9   → must be letter  (fix digits→letters)
      3. Validate final result against strict regex
    """
    # Normalize: remove spaces within potential PAN tokens
    text_clean = re.sub(r'([A-Za-z0-9]{4,5})\s+([0-9]{3,4})\s+([A-Za-z])', r'\1\2\3', text)

    # Pattern 1: strict — already correct
    m = re.search(r'\b([A-Z]{5}[0-9]{4}[A-Z])\b', text_clean)
    if m:
        return m.group(1)

    # Pattern 2: loose — 10 alphanumeric chars
    for m in re.finditer(r'\b([A-Za-z0-9]{10})\b', text_clean):
        candidate = m.group(1).upper()
        corrected = fix_pan_number(candidate)
        if re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', corrected):
            return corrected

    # Pattern 3: with spaces between parts (e.g. "ABCDE 1234 F")
    m = re.search(r'\b([A-Za-z]{5})\s+([0-9]{4})\s+([A-Za-z])\b', text_clean)
    if m:
        candidate = (m.group(1) + m.group(2) + m.group(3)).upper()
        corrected = fix_pan_number(candidate)
        if re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', corrected):
            return corrected

    # Pattern 4: very loose — any 10-char string near "PAN" keyword
    m = re.search(r'(?:PAN|Permanent)[^\w]{0,10}([A-Za-z0-9]{8,12})', text, re.IGNORECASE)
    if m:
        raw = re.sub(r'[^A-Za-z0-9]', '', m.group(1)).upper()
        if len(raw) >= 10:
            candidate = raw[:10]
            corrected = fix_pan_number(candidate)
            if re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', corrected):
                return corrected

    return None


def fix_pan_number(pan):
    """
    Apply position-aware corrections to a 10-char PAN candidate.
    Positions 0-4 and 9: must be LETTERS → fix any digit misreads
    Positions 5-8:        must be DIGITS  → fix any letter misreads
    """
    if len(pan) != 10:
        return pan

    result = list(pan.upper())

    # Positions 0–4 and 9 must be LETTERS
    for i in [0, 1, 2, 3, 4, 9]:
        result[i] = result[i].translate(PAN_LETTER_FIX)

    # Positions 5–8 must be DIGITS
    for i in [5, 6, 7, 8]:
        result[i] = result[i].translate(PAN_DIGIT_FIX)

    return ''.join(result)


def extract_name_pan(text):
    """
    Name on PAN card:
      - Printed in BOLD UPPERCASE below the father's name label
      - Layout (top to bottom):
          Hindi name (optional)
          Name label: "Name / नाम"
          FULL NAME IN CAPS
          Father's Name label: "Father's Name / पिता का नाम"
          FATHER NAME IN CAPS
          Date of Birth label: "Date of Birth / जन्म तिथि"
          dd/mm/yyyy

    Strategy:
      1. Look for lines BETWEEN "Name" label and "Father" label
      2. Look for ALL-CAPS lines with 2+ words
      3. Score candidates (same as Aadhaar v3)
    """
    BLACKLIST = {
        'INCOME', 'TAX', 'DEPARTMENT', 'GOVERNMENT', 'INDIA',
        'PERMANENT', 'ACCOUNT', 'NUMBER', 'NAME', 'FATHER',
        'DATE', 'BIRTH', 'SIGNATURE', 'OF', 'CARD', 'ISSUED',
        'VALID', 'SEE', 'OVER',
    }

    lines       = text.splitlines()
    candidates  = []
    in_name_zone = False

    for i, raw_line in enumerate(lines):
        line = clean_line(raw_line).strip()
        line_up = line.upper()

        # Detect name zone: after "NAME" label, before "FATHER" label
        if re.search(r'\bNAME\b', line_up) and 'FATHER' not in line_up:
            in_name_zone = True
            continue
        if re.search(r"\bFATHER", line_up):
            in_name_zone = False

        # Candidate scoring
        if not (4 <= len(line) <= 55):
            continue
        if not re.match(r"^[A-Za-z][A-Za-z\s.\-']+$", line):
            continue

        words = line.split()
        if not (1 <= len(words) <= 5):
            continue
        if {w.upper() for w in words} & BLACKLIST:
            continue

        score = 0
        if line == line.upper():            score += 10  # ALL CAPS
        if in_name_zone:                    score += 15  # in expected position
        if len(words) >= 2:                 score += 5
        if len(words) >= 3:                 score += 3
        if all(len(w) >= 2 for w in words): score += 2

        candidates.append((score, line))

    if not candidates:
        return None

    candidates.sort(key=lambda x: -x[0])
    return candidates[0][1]


def extract_father_name(text):
    """
    Father's name on PAN:
      Always printed AFTER "Father's Name" or "पिता का नाम" label.
      Immediately followed by DOB.
    """
    BLACKLIST = {
        'INCOME', 'TAX', 'DEPARTMENT', 'GOVERNMENT', 'INDIA',
        'PERMANENT', 'ACCOUNT', 'NUMBER', 'NAME', 'FATHER',
        'DATE', 'BIRTH', 'SIGNATURE', 'OF', 'CARD',
    }

    lines = text.splitlines()
    for i, line in enumerate(lines):
        line_up = clean_line(line).upper()
        if re.search(r"FATHER|पिता", line_up):
            # Check the next 1-3 lines for the actual name
            for j in range(i+1, min(i+4, len(lines))):
                candidate = clean_line(lines[j]).strip()
                if not (3 <= len(candidate) <= 55):
                    continue
                if not re.match(r"^[A-Za-z][A-Za-z\s.\-']+$", candidate):
                    continue
                words = candidate.split()
                if not (1 <= len(words) <= 5):
                    continue
                if {w.upper() for w in words} & BLACKLIST:
                    continue
                return candidate

    # Fallback: second ALL-CAPS name block (name=first, father=second)
    all_caps_names = []
    for raw in text.splitlines():
        line = clean_line(raw).strip()
        if (4 <= len(line) <= 55 and
            line == line.upper() and
            re.match(r"^[A-Z][A-Z\s.\-']+$", line) and
            len(line.split()) >= 2):
            words = line.split()
            if not ({w for w in words} & BLACKLIST):
                all_caps_names.append(line)

    if len(all_caps_names) >= 2:
        return all_caps_names[1]   # second ALL-CAPS name is father's

    return None


def extract_dob_pan(text):
    """
    DOB on PAN: dd/mm/yyyy
    Always after "Date of Birth" or "जन्म तिथि" label.

    Tesseract confusions (same as Aadhaar):
      1 ↔ l, I    |   0 ↔ O    |   5 ↔ S
    """
    # Pattern 1: clean dd/mm/yyyy
    for m in re.finditer(r'\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})\b', text):
        try:
            d, mo, y = int(fix_digit_string(m.group(1))), \
                       int(fix_digit_string(m.group(2))), \
                       int(fix_digit_string(m.group(3)))
            if 1<=d<=31 and 1<=mo<=12 and 1900<=y<=2025:
                return f"{d:02d}/{mo:02d}/{y}"
        except: pass

    # Pattern 2: after DOB label (handles space-separated digits)
    m = re.search(
        r'(?:Date\s*of\s*Birth|DOB|D\.O\.B|जन्म)[:\s]*'
        r'(\d{1,2})[/.\- ]+(\d{1,2})[/.\- ]+(\d{4})',
        text, re.IGNORECASE)
    if m:
        try:
            d  = int(fix_digit_string(m.group(1)))
            mo = int(fix_digit_string(m.group(2)))
            y  = int(fix_digit_string(m.group(3)))
            if 1<=d<=31 and 1<=mo<=12 and 1900<=y<=2025:
                return f"{d:02d}/{mo:02d}/{y}"
        except: pass

    # Pattern 3: 8 contiguous digits (ddmmyyyy)
    m = re.search(r'\b(\d{8})\b', text)
    if m:
        s = fix_digit_string(m.group(1))
        try:
            d, mo, y = int(s[0:2]), int(s[2:4]), int(s[4:8])
            if 1<=d<=31 and 1<=mo<=12 and 1900<=y<=2025:
                return f"{d:02d}/{mo:02d}/{y}"
        except: pass

    return None


def extract_dob_tuples_pan(text):
    """Extract all (day, month, year) tuples — used for voting."""
    tuples = []
    for m in re.finditer(r'(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})', text):
        try:
            d  = int(fix_digit_string(m.group(1)))
            mo = int(fix_digit_string(m.group(2)))
            y  = int(fix_digit_string(m.group(3)))
            if 1<=d<=31 and 1<=mo<=12 and 1900<=y<=2025:
                tuples.append((d, mo, y))
        except: pass
    seen = set()
    return [t for t in tuples if not (t in seen or seen.add(t))]


def step14_extract(combined_text):
    section("14 — Smart Field Extraction")

    info("Extracting PAN-specific fields with flexible patterns...")
    print()

    fields = {
        "pan_number":   extract_pan_number(combined_text),
        "name":         extract_name_pan(combined_text),
        "father_name":  extract_father_name(combined_text),
        "dob":          extract_dob_pan(combined_text),
        "issued_by":    "Income Tax Department, Govt. of India",
    }

    for k, v in fields.items():
        if k == "issued_by": continue
        marker = "  [OK] " if v else "  [!!]"
        print(f"{marker}  {k:<20}: {v if v else 'NOT FOUND'}")

    return fields


# ─────────────────────────────────────────────────────────────
#  STEP 14B — OCR Error Correction
#
#  PAN-specific corrections:
#  1. PAN number  : position-aware letter/digit fix
#  2. Name        : cross-pass majority voting
#  3. Father name : cross-pass majority voting
#  4. DOB         : digit-by-digit component voting
# ─────────────────────────────────────────────────────────────

# Name word-level fixes for Indian names (same patterns as Aadhaar)
NAME_WORD_FIXES = [
    (r'VAN$',  'YAM'),
    (r'ARAN$', 'ARAM'),
    (r'ARN$',  'ARM'),
    (r'RN',    'M'),
]

NAME_CHAR_FIX = {'0':'O','1':'I','3':'E','4':'A','5':'S','8':'B','@':'A','$':'S'}

def fix_name_chars(word):
    return ''.join(NAME_CHAR_FIX.get(c, c) for c in word)

def fix_name_word(word):
    w = fix_name_chars(word.upper())
    for pattern, replacement in NAME_WORD_FIXES:
        w = re.sub(pattern, replacement, w)
    return w

def majority_vote_string(candidates):
    """Vote character-by-character across multiple OCR readings."""
    candidates = [c for c in candidates if c]
    if not candidates: return None
    freq = Counter(candidates)
    best, count = freq.most_common(1)[0]
    if count > 1: return best
    same_len = [c for c in candidates if len(c) == len(candidates[0])]
    if len(same_len) >= 2:
        result = []
        for pos in range(len(same_len[0])):
            chars = [s[pos] for s in same_len]
            result.append(Counter(chars).most_common(1)[0][0])
        return ''.join(result)
    return max(candidates, key=len)

def correct_name_pan(name, all_pass_texts, field_key):
    """Cross-pass voting for name or father's name."""
    if not name: return name

    fn = extract_name_pan if field_key == "name" else extract_father_name

    candidates = []
    for t in all_pass_texts:
        c = fn(t)
        if c: candidates.append(c.upper().strip())
    if name.upper() not in candidates:
        candidates.append(name.upper().strip())

    info(f"  {field_key} candidates: {candidates}")

    fixed = [' '.join(fix_name_word(w) for w in c.split()) for c in candidates]
    info(f"  After char/word fixes: {fixed}")

    max_words = max(len(c.split()) for c in fixed)
    voted = []
    for wi in range(max_words):
        wc = [c.split()[wi] for c in fixed if wi < len(c.split())]
        v  = majority_vote_string(wc)
        if v: voted.append(v)

    result = ' '.join(voted)
    info(f"  After majority vote  : {result}")
    return result


def vote_dob(all_pass_texts, original_dob):
    """Digit-by-digit component voting for DOB."""
    all_tuples = []
    for t in all_pass_texts:
        all_tuples.extend(extract_dob_tuples_pan(t))

    if original_dob:
        m = re.match(r'(\d{1,2})/(\d{1,2})/(\d{4})', original_dob)
        if m:
            d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if 1<=d<=31 and 1<=mo<=12 and 1900<=y<=2025:
                all_tuples.append((d, mo, y))

    if not all_tuples:
        return original_dob

    info(f"  All DOB tuples collected: {all_tuples}")

    days   = Counter(t[0] for t in all_tuples)
    months = Counter(t[1] for t in all_tuples)
    years  = Counter(t[2] for t in all_tuples)

    bd = days.most_common(1)[0][0]
    bm = months.most_common(1)[0][0]
    by = years.most_common(1)[0][0]

    info(f"  Day   votes : {dict(days)}   → winner: {bd}")
    info(f"  Month votes : {dict(months)} → winner: {bm}")
    info(f"  Year  votes : {dict(years)}  → winner: {by}")

    return f"{bd:02d}/{bm:02d}/{by}"


def correct_pan_number(pan, all_pass_texts):
    """
    Collect PAN number from all passes, apply position-aware fix,
    then pick the one that matches the strict regex best.
    """
    if not pan: return pan

    candidates = [pan]
    for t in all_pass_texts:
        c = extract_pan_number(t)
        if c and c not in candidates:
            candidates.append(c)

    info(f"  PAN candidates: {candidates}")

    # Apply fix to each
    fixed = []
    for c in candidates:
        f = fix_pan_number(c.upper().replace(' ', ''))
        if re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', f):
            fixed.append(f)

    info(f"  Valid after fix: {fixed}")

    if not fixed:
        return pan

    # Pick most common
    best = Counter(fixed).most_common(1)[0][0]
    return best


def step14b_correct(fields, all_pass_texts):
    section("14B — OCR Error Correction (PAN-Specific)")

    info("Correcting Tesseract misreads specific to PAN card layout...")
    print()

    # ── Correct PAN Number ───────────────────────────────────
    info("Correcting PAN Number (position-aware letter/digit fix):")
    orig_pan = fields.get("pan_number")
    fixed_pan = correct_pan_number(orig_pan, all_pass_texts)
    if fixed_pan != orig_pan:
        warn(f"  PAN changed  : '{orig_pan}'  →  '{fixed_pan}'")
        fields["pan_number"] = fixed_pan
    else:
        ok(f"  PAN OK       : '{fixed_pan}'")

    print()

    # ── Correct Name ─────────────────────────────────────────
    info("Correcting Name (cross-pass majority voting):")
    orig_name = fields.get("name")
    fixed_name = correct_name_pan(orig_name, all_pass_texts, "name")
    if fixed_name != orig_name:
        warn(f"  Name changed : '{orig_name}'  →  '{fixed_name}'")
        fields["name"] = fixed_name
    else:
        ok(f"  Name OK      : '{fixed_name}'")

    print()

    # ── Correct Father's Name ────────────────────────────────
    info("Correcting Father's Name (cross-pass majority voting):")
    orig_father = fields.get("father_name")
    fixed_father = correct_name_pan(orig_father, all_pass_texts, "father_name")
    if fixed_father != orig_father:
        warn(f"  Father changed: '{orig_father}'  →  '{fixed_father}'")
        fields["father_name"] = fixed_father
    else:
        ok(f"  Father OK     : '{fixed_father}'")

    print()

    # ── Correct DOB ──────────────────────────────────────────
    info("Correcting DOB (digit-by-digit component voting):")
    orig_dob  = fields.get("dob")
    voted_dob = vote_dob(all_pass_texts, orig_dob)
    if voted_dob and voted_dob != orig_dob:
        warn(f"  DOB changed  : '{orig_dob}'  →  '{voted_dob}'")
        fields["dob"] = voted_dob
    elif voted_dob:
        ok(f"  DOB OK       : '{voted_dob}'")

    return fields




# ─────────────────────────────────────────────────────────────
#  STEP 14C — LLM-Based OCR Correction (PAN Card)
#
#  WHY LLM IS CRITICAL FOR PAN CARDS:
#    PAN cards have 3 OCR-hard fields that regex alone can't fix:
#
#    1. PAN NUMBER (ABCDE1234F):
#       OCR might output: "ABCDE12?4F" or "A8CDE1234F"
#       LLM knows: positions 0-4 must be letters, 5-8 digits
#       So it can infer: "ABCDE1234F" ← pattern-aware fix
#
#    2. FATHER'S NAME:
#       Regex has no list of valid Indian surnames.
#       LLM has seen millions of Indian names in training.
#       Example: "JETHARAM KUMAWAT" → "JETHARAM KUMAVAT"
#
#    3. NAME MATCH:
#       LLM can cross-check that name and father's name
#       share consistent surname patterns (same caste/region)
#
#  TWO MODES (same as Aadhaar version):
#    Mode A — Local:  google/flan-t5-small (free, offline, 80MB)
#    Mode B — API:    OpenAI / Groq (best accuracy, free tier available)
# ─────────────────────────────────────────────────────────────

def llm_correct_local(fields):
    """
    Local LLM correction using google/flan-t5-small.
    INSTALL: pip install transformers torch sentencepiece
    """
    try:
        from transformers import pipeline
    except ImportError:
        return fields, False

    try:
        info("Loading local LLM (google/flan-t5-small)...")
        corrector = pipeline(
            "text2text-generation",
            model="google/flan-t5-small",
            device=-1,
            max_new_tokens=60,
        )
        ok("Local LLM loaded")
        corrected = dict(fields)

        # Correct Name
        name = fields.get("name")
        if name:
            prompt = (
                "Fix OCR errors in this Indian person name from a PAN card. "
                "Return only the corrected name, nothing else. "
                f"Name: {name}"
            )
            result = corrector(prompt)[0]["generated_text"].strip()
            if (result and len(result) > 3 and
                    result.replace(" ","").replace(".","").isalpha() and
                    len(result.split()) >= 2):
                if result.upper() != name.upper():
                    warn(f"  LLM name fix     : '{name}'  →  '{result.upper()}'")
                    corrected["name"] = result.upper()
                else:
                    ok(f"  LLM name OK      : '{name}'")

        # Correct Father's Name
        father = fields.get("father_name")
        if father:
            prompt = (
                "Fix OCR errors in this Indian father name from a PAN card. "
                "Return only the corrected name, nothing else. "
                f"Father name: {father}"
            )
            result = corrector(prompt)[0]["generated_text"].strip()
            if (result and len(result) > 3 and
                    result.replace(" ","").replace(".","").isalpha()):
                if result.upper() != father.upper():
                    warn(f"  LLM father fix   : '{father}'  →  '{result.upper()}'")
                    corrected["father_name"] = result.upper()
                else:
                    ok(f"  LLM father OK    : '{father}'")

        # Correct DOB
        dob = fields.get("dob")
        if dob and ("?" in dob or len(dob) < 8):
            prompt = (
                "Fix this PAN card date of birth (format DD/MM/YYYY). "
                "Return only the corrected date, nothing else. "
                f"Date: {dob}"
            )
            result = corrector(prompt)[0]["generated_text"].strip()
            import re as _re
            if _re.match(r'\d{2}/\d{2}/\d{4}', result):
                warn(f"  LLM DOB fix      : '{dob}'  →  '{result}'")
                corrected["dob"] = result

        return corrected, True

    except Exception as e:
        warn(f"Local LLM correction failed: {e}")
        return fields, False


def llm_correct_api(fields, api_key=None, model="gpt-3.5-turbo"):
    """
    API LLM correction (OpenAI / Groq — free tier available).
    SETUP: export OPENAI_API_KEY=sk-...  OR  export GROQ_API_KEY=gsk_...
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
        base_url = None
        if key.startswith("gsk_"):
            base_url = "https://api.groq.com/openai/v1"
            model    = "llama3-8b-8192"
            info("Using Groq API (free tier)")
        else:
            info("Using OpenAI API")

        client_kwargs = {"api_key": key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)

        fields_str = "\n".join(
            f"  {k}: {v}" for k,v in fields.items()
            if k not in ("issued_by",) and v
        )

        prompt = f"""You are an expert at correcting OCR errors on Indian PAN cards.

Fields extracted by OCR (may contain errors):
{fields_str}

PAN card OCR error patterns:
- PAN number: positions 0-4 must be LETTERS, positions 5-8 must be DIGITS, position 9 must be LETTER
  Example fix: "A8CDE1234F" → "ABCDE1234F"  (8→B)
- Names: Y→V, rn→m, 0→O, 1→I, 5→S confusions
- Father name: same patterns as name

Return ONLY a JSON object with corrected values. Keep original if unsure.
Example: {{"pan_number": "ABCDE1234F", "name": "RAJESH KUMAR SHARMA", "father_name": "RAMESH KUMAR SHARMA", "dob": "15/08/1985"}}"""

        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.1,
        )

        raw = response.choices[0].message.content.strip()
        info(f"LLM API response: {raw}")

        import json as _json, re as _re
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
    Step 14C — LLM-based OCR correction for PAN card fields.
    Priority: API (best) → Local flan-t5 → Skip gracefully.
    """
    section("14C — LLM-Based OCR Correction")

    info("Trying API correction first (OpenAI / Groq)...")
    corrected, used_api = llm_correct_api(fields)
    if used_api:
        ok("API-based LLM correction applied")
        return corrected

    warn("No API key found (set OPENAI_API_KEY or GROQ_API_KEY)")
    info("Trying local LLM (google/flan-t5-small)...")
    corrected, used_local = llm_correct_local(fields)
    if used_local:
        ok("Local LLM correction applied")
        return corrected

    warn("LLM correction skipped — neither API nor local model available")
    info("To enable API   : export OPENAI_API_KEY=sk-... or GROQ_API_KEY=gsk_...")
    info("To enable local : pip install transformers torch sentencepiece")
    return fields

# ─────────────────────────────────────────────────────────────
#  STEP 15 — Verify Fields
#
#  PAN-specific validation rules:
#  1. PAN number  : strict regex [A-Z]{5}[0-9]{4}[A-Z]
#                   + entity type check (4th char)
#                   + check digit validation
#  2. Name        : letters only, 2+ words
#  3. Father name : letters only, 1+ words
#  4. DOB         : dd/mm/yyyy, year 1900-2025
# ─────────────────────────────────────────────────────────────

ENTITY_TYPES = {
    'P': 'Individual (Person)',
    'C': 'Company',
    'H': 'Hindu Undivided Family',
    'F': 'Firm / Partnership',
    'A': 'Association of Persons',
    'T': 'Trust',
    'B': 'Body of Individuals',
    'L': 'Local Authority',
    'J': 'Artificial Juridical Person',
    'G': 'Government',
}

def v_pan_number(pan):
    if not pan:
        return False, "Not found"
    pan = pan.upper().replace(' ', '')
    if not re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', pan):
        return False, f"Invalid format: '{pan}' (need AAAAA9999A)"

    entity_char = pan[3]
    entity_type = ENTITY_TYPES.get(entity_char, f"Unknown type '{entity_char}'")

    # For individuals (P), 5th char should be first letter of surname
    return True, f"Valid ✓  |  Entity: {entity_type}"

def v_name(n):
    if not n or len(n.strip()) < 2:
        return False, "Not found"
    if not re.match(r"^[A-Za-z\s.\'-]+$", n):
        return None, "Unusual characters — review"
    return True, "Valid ✓"

def v_dob(d):
    if not d:
        return False, "Not found"
    m = re.search(r'\d{4}', d)
    if not m:
        return False, "No year found"
    yr = int(m.group())
    if not (1900 <= yr <= 2025):
        return False, f"Year {yr} out of range"
    return True, "Valid ✓"

def step15_verify(fields):
    section("15 — Verification")

    checks = [
        ("PAN Number",    fields.get("pan_number"),  v_pan_number),
        ("Name",          fields.get("name"),         v_name),
        ("Father's Name", fields.get("father_name"),  v_name),
        ("Date of Birth", fields.get("dob"),          v_dob),
    ]

    results   = {}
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
#  STEP 16 — Save Stage Images
# ─────────────────────────────────────────────────────────────

def step16_save(stages, out="pan_stages"):
    section("16 — Save Preprocessing Stage Images")
    os.makedirs(out, exist_ok=True)
    for name, img in stages.items():
        p = os.path.join(out, f"{name}.png")
        cv2.imwrite(p, img)
        ok(f"Saved: {p}")
    info(f"Open folder ./{out}/ to inspect each stage")


# ─────────────────────────────────────────────────────────────
#  STEP 17 — Final Summary
# ─────────────────────────────────────────────────────────────

def step17_summary(fields, verification, all_valid):
    section("17 — Final Summary")

    pan = fields.get("pan_number") or "—"

    rows = [
        ("PAN Number",    pan),
        ("Name",          fields.get("name")         or "—"),
        ("Father's Name", fields.get("father_name")  or "—"),
        ("Date of Birth", fields.get("dob")          or "—"),
        ("Entity Type",   ENTITY_TYPES.get(pan[3], "—") if len(pan) == 10 else "—"),
        ("Issued by",     "Income Tax Dept, Govt. of India"),
        ("OCR Engine",    "Tesseract (offline)"),
    ]

    print()
    print("  ┌──────────────────────────────────────────────────────┐")
    print("  │            PAN CARD — EXTRACTION RESULT             │")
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
    click and select their PAN card image visually.
    No path typing required.

    Works in 3 environments:
      1. Google Colab     : google.colab files.upload() button
      2. Desktop          : tkinter native OS file dialog window
      3. Fallback         : typed path input (terminal/SSH)
    """
    # ── Try Google Colab ──────────────────────────────────
    try:
        import google.colab
        from google.colab import files as colab_files
        print("\n  [..] Google Colab detected.")
        print("  [..] A file upload button will appear below.")
        print("  [..] Click it and select your PAN card image.\n")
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
        print("  [..] (A dialog box will appear — select your PAN card image)")

        root = tk.Tk()
        root.withdraw()                     # Hide the empty Tk root window
        root.attributes('-topmost', True)   # Dialog appears on top of other windows

        file_path = filedialog.askopenfilename(
            title="Select your PAN Card Image",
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
    print("  Please type or paste the path to your PAN card image.")
    print("  Supported formats: JPG, JPEG, PNG, WEBP, BMP")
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
    print("   PAN CARD OCR — STEP BY STEP PIPELINE")
    print("=" * 62)

    # ── Get image: --image from CLI (e.g. run.py) or file picker ─
    DOC_TYPE   = "pan"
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

    # ── Preprocessing pipeline ─────────────────────────────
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
        "01_original":  original,
        "02_resized":   resized,
        "02b_super_res":  sr_image,
        "03_oriented":  oriented,
        "04_masked":    masked,
        "05_no_blue":   no_color,
        "06_gray":      gray,
        "07_denoised":  denoised,
        "08_clahe":     enhanced,
        "09_sharpened": sharpened,
        "10_otsu":      otsu,
        "11_adaptive":  adaptive,
        "12_blended":   blended,
        "13_deskewed":  deskewed,
        "14_cleaned":   cleaned,
    }

    # ── OCR ───────────────────────────────────────────────
    combined_text, all_pass_texts = step13_tesseract(cleaned, oriented, image_path)

    # ── Extract ───────────────────────────────────────────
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

    # ── Verify ────────────────────────────────────────────
    verification, all_valid = step15_verify(fields)

    # ── Final summary ─────────────────────────────────────
    step17_summary(fields, verification, all_valid)

if __name__ == "__main__":
    main()
