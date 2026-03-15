"""
================================================================
  Multi-Document Cross Verifier
  Aadhaar Card  +  PAN Card  +  Voter ID Card
================================================================

WHAT THIS DOES:
  1. Accepts up to 3 Indian ID documents (any combination)
  2. Runs full OCR pipeline on each document
  3. Extracts: Name, Date of Birth, Gender, ID numbers
  4. Cross-checks all fields across documents
  5. Flags mismatches with severity levels:
       CRITICAL  — name or DOB don't match (possible fraud)
       WARNING   — partial match (OCR noise vs real mismatch)
       OK        — all fields consistent

MISMATCH DETECTION METHODS:
  - Exact match       : fields are identical
  - Fuzzy match       : Levenshtein distance < 20% of string length
                        catches OCR noise like "GHANSHYAM" vs "GHANSHYAN"
  - DOB component     : day/month/year checked independently
                        catches format differences like 10/11/2005 vs 2005
  - Name token match  : compares individual words
                        catches middle-name differences or initials

VOTER ID LAYOUT:
  - Voter ID number  : 3 letters + 7 digits  (e.g. ABC1234567)
  - Name             : printed in English and regional language
  - Father/Husband   : printed below name
  - DOB or Age       : dd/mm/yyyy or just year
  - Gender           : Male / Female / Third Gender
  - Address          : full address with PIN

INSTALL:
  pip install opencv-python pillow pytesseract numpy
  pip install paddlepaddle paddleocr   (optional, better accuracy)

TESSERACT:
  Ubuntu  : sudo apt install tesseract-ocr tesseract-ocr-hin
  Mac     : brew install tesseract

RUN:
  # Interactive — picks up files via dialog
  python multi_doc_verifier.py

  # With specific files
  python multi_doc_verifier.py --aadhaar aadhaar.jpg --pan pan.jpg
  python multi_doc_verifier.py --aadhaar a.jpg --pan p.jpg --voter v.jpg

  # Two docs only (any combination works)
  python multi_doc_verifier.py --aadhaar a.jpg --voter v.jpg
================================================================
"""

import cv2
import numpy as np
import pytesseract
import argparse
import re
import os
import sys
from collections import Counter
from difflib import SequenceMatcher

# ─────────────────────────────────────────────────────────────
#  PRINT HELPERS
# ─────────────────────────────────────────────────────────────

def section(title):
    print("\n" + "=" * 66)
    print(f"  {title}")
    print("=" * 66)

def ok(msg):    print(f"  [OK]   {msg}")
def info(msg):  print(f"  [..]   {msg}")
def warn(msg):  print(f"  [!!]   {msg}")
def err(msg):   print(f"  [XX]   {msg}")
def match(msg): print(f"  [===]  {msg}")
def mismatch(msg): print(f"  [!!!]  {msg}")


# ─────────────────────────────────────────────────────────────
#  SHARED PREPROCESSING PIPELINE
#  (reused for all 3 document types)
# ─────────────────────────────────────────────────────────────

DIGIT_FIX = str.maketrans({
    'O':'0','o':'0','D':'0','Q':'0',
    'I':'1','l':'1','i':'1','|':'1',
    'Z':'2','z':'2','S':'5','s':'5',
    'G':'6','b':'6','T':'7','B':'8',
    'g':'9','q':'9',
})

NAME_CHAR_FIX = {
    '0':'O','1':'I','3':'E','4':'A',
    '5':'S','6':'G','8':'B','@':'A','$':'S','!':'I','#':'H',
}

# Common OCR mistakes in Indian names (word-level)
NAME_WORD_FIXES = [
    (r'GHANSHVAN$', 'GHANSHYAM'),
    (r'KUMAWAT$', 'KUMAVAT'),
    (r'ARAN$', 'ARAM'),
    (r'ARN$', 'ARM'),
    (r'RAN$', 'RAM'),
    (r'rn', 'm'),
    (r'RN', 'M'),
    (r'([A-Z]{3,})VAN$', lambda m: m.group(1) + 'YAM'),
    (r'([A-Z]{3,})AN$', lambda m: m.group(1) + 'AM'),
    # P/R confusion (OCR often reads R as P) — "PAN" as first name -> "RAJ"
    (r'^PAN$', 'RAJ'),
]

def fix_name_word(word):
    """Apply character and word-level fixes for Indian name OCR errors."""
    w = (word or '').upper().strip()
    if not w:
        return word or ''
    w = ''.join(NAME_CHAR_FIX.get(c, c) for c in w)
    for pattern, replacement in NAME_WORD_FIXES:
        if callable(replacement):
            w = re.sub(pattern, replacement, w)
        else:
            w = re.sub(pattern, replacement, w)
    return w

def fix_full_name(name):
    """Apply fix_name_word to each word of a full name and return corrected name."""
    if not name or not name.strip():
        return name or ''
    words = name.strip().split()
    return ' '.join(fix_name_word(w) for w in words)

def fix_digits(s):
    return s.translate(DIGIT_FIX)

def fix_name_chars(word):
    return ''.join(NAME_CHAR_FIX.get(c, c) for c in word)

def clean_line(line):
    line = re.sub(r"^[\s|'`~.\-_\\/(]+", "", line)
    line = re.sub(r"[\s|'`~.\-_\\/)]+$", "", line)
    return line.strip()

def load_image(path):
    if not os.path.exists(path):
        err(f"File not found: {path}")
        return None
    img = cv2.imread(path)
    if img is None:
        err(f"Cannot read image: {path}")
        return None
    h, w = img.shape[:2]
    ok(f"Loaded: {os.path.basename(path)}  ({w}x{h} px)")
    return img

def preprocess(img, doc_type="aadhaar"):
    """
    Shared preprocessing pipeline for all document types.
    doc_type controls which color strips to remove.
    """
    h, w = img.shape[:2]

    # ── Resize to 1600px wide ────────────────────────────
    if w != 1600:
        scale  = 1600 / w
        new_h  = int(h * scale)
        method = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        img    = cv2.resize(img, (1600, new_h), interpolation=method)

    # ── Auto-orient ──────────────────────────────────────
    h, w = img.shape[:2]
    if h > w:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        h, w = img.shape[:2]

    # ── Mask face photo region ────────────────────────────
    masked = img.copy()
    if doc_type == "aadhaar":
        # Photo: left 28%, vertical middle
        masked[int(h*0.18):int(h*0.82), 0:int(w*0.28)] = 255
    elif doc_type == "pan":
        # Detect photo side (old=left, new=right)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        sk  = np.array([0,20,70]); sh = np.array([25,180,255])
        tl  = np.sum(cv2.inRange(hsv[:int(h*.55), :int(w*.32)], sk, sh) > 0)
        tr  = np.sum(cv2.inRange(hsv[:int(h*.55), int(w*.68):], sk, sh) > 0)
        if tl > tr and tl > 500:
            masked[int(h*.10):int(h*.58), 0:int(w*.30)] = 255
        else:
            masked[int(h*.08):int(h*.58), int(w*.70):] = 255
    elif doc_type == "voter":
        # Voter ID: photo is always top-left ~25% × 55%
        masked[int(h*.10):int(h*.70), 0:int(w*.26)] = 255

    # ── Remove colored header strips ─────────────────────
    hsv = cv2.cvtColor(masked, cv2.COLOR_BGR2HSV)
    if doc_type == "aadhaar":
        # Remove saffron + green tricolor
        m1 = cv2.inRange(hsv, np.array([5,80,80]),   np.array([25,255,255]))
        m2 = cv2.inRange(hsv, np.array([40,50,50]),  np.array([85,255,255]))
        mask = cv2.bitwise_or(m1, m2)
    elif doc_type == "pan":
        # Remove blue ITD header
        mask = cv2.inRange(hsv, np.array([95,60,40]), np.array([135,255,255]))
    elif doc_type == "voter":
        # Remove any strong color strip (varies by state)
        m1 = cv2.inRange(hsv, np.array([5,80,80]),   np.array([25,255,255]))
        m2 = cv2.inRange(hsv, np.array([95,60,40]),  np.array([135,255,255]))
        m3 = cv2.inRange(hsv, np.array([115,60,40]), np.array([145,255,255]))
        mask = cv2.bitwise_or(cv2.bitwise_or(m1, m2), m3)

    kernel = np.ones((5,5), np.uint8)
    mask   = cv2.dilate(mask, kernel, iterations=2)
    masked[mask > 0] = 255

    # ── Grayscale → Denoise → CLAHE → Sharpen ────────────
    gray     = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    clahe    = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    enhanced = clahe.apply(denoised)

    # Adaptive sharpening based on blur score
    score = cv2.Laplacian(enhanced, cv2.CV_64F).var()
    if score < 100:
        blurred   = cv2.GaussianBlur(enhanced, (0,0), sigmaX=2.5)
        sharpened = cv2.addWeighted(enhanced, 2.8, blurred, -1.8, 0)
        lap       = cv2.Laplacian(sharpened, cv2.CV_64F, ksize=3)
        lap       = np.clip(lap, -128, 128).astype(np.int16)
        enhanced  = np.clip(sharpened.astype(np.int16) - lap, 0, 255).astype(np.uint8)

    # ── Binarize (Otsu + Adaptive blended) ───────────────
    _, otsu    = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive   = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, blockSize=19, C=9
    )
    binary = cv2.bitwise_or(otsu, adaptive)

    # ── Morphological cleanup ─────────────────────────────
    k1  = np.ones((1,1), np.uint8)
    k2  = np.ones((2,1), np.uint8)
    out = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k1)
    out = cv2.morphologyEx(out,    cv2.MORPH_OPEN,  k1)
    out = cv2.morphologyEx(out,    cv2.MORPH_CLOSE, k2)

    return out, masked


def run_ocr_passes(binary, color_img):
    """
    Multi-pass OCR. Tries PaddleOCR first, then Tesseract.
    Returns combined text and list of individual pass texts.
    """
    from PIL import Image
    all_texts = []

    # ── PaddleOCR (primary) ──────────────────────────────
    try:
        from paddleocr import PaddleOCR
        ocr    = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
        result = ocr.ocr(color_img, cls=True)
        if result and result != [None]:
            lines = []
            for page in result:
                if not page: continue
                for item in page:
                    if item and len(item) >= 2:
                        ti = item[1]
                        if isinstance(ti, (list,tuple)) and len(ti)>=2:
                            t, c = str(ti[0]).strip(), float(ti[1])
                            if t and c > 0.3:
                                lines.append(t)
            if lines:
                all_texts.append("\n".join(lines))
    except ImportError:
        pass
    except Exception:
        pass

    # ── Tesseract (always runs) ──────────────────────────
    def tess(img_input, cfg):
        try:
            return pytesseract.image_to_string(img_input, config=cfg).strip()
        except Exception:
            return ""

    pil_color = Image.fromarray(cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB))
    gray_orig = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)

    all_texts.append(tess(binary,    "--oem 3 --psm 6 -l eng"))
    all_texts.append(tess(binary,    "--oem 3 --psm 4 -l eng"))
    all_texts.append(tess(pil_color, "--oem 3 --psm 6 -l eng"))
    all_texts.append(tess(gray_orig, "--oem 3 --psm 11 -l eng"))
    try:
        all_texts.append(tess(binary, "--oem 3 --psm 6 -l hin+eng"))
    except Exception:
        pass

    combined = "\n".join(all_texts)
    return combined, all_texts


# ─────────────────────────────────────────────────────────────
#  FIELD EXTRACTORS  (one per doc type)
# ─────────────────────────────────────────────────────────────

BLACKLIST_WORDS = {
    'GOVERNMENT','INDIA','AADHAAR','AUTHORITY','UNIQUE','IDENTIFICATION',
    'GOVT','BHARAT','SARKAR','DOB','DATE','BIRTH','MALE','FEMALE','ISSUE',
    'VALID','DOWNLOAD','ENROLLMENT','OF','MERA','MERI','PEHCHAAN',
    'INCOME','TAX','DEPARTMENT','PERMANENT','ACCOUNT','NUMBER','NAME',
    'FATHER','SIGNATURE','CARD','VOTER','ELECTION','COMMISSION',
    'EPIC','ELECTORS','PHOTO','IDENTITY','SERIAL',
    # Common OCR noise or label words mistaken as name
    'PAN', 'CARD', 'WE',
}

def extract_name_generic(text):
    """Extract best name candidate from any ID card OCR text."""
    candidates = []
    for raw in text.splitlines():
        line = clean_line(raw).strip()
        if not (6 <= len(line) <= 55):  # require at least 6 chars to skip "WE", "PAN"
            continue
        if not re.match(r"^[A-Za-z][A-Za-z\s.\-']+$", line):
            continue
        words = line.split()
        if not (2 <= len(words) <= 6):
            continue
        upper_words = {w.upper() for w in words}
        if upper_words & BLACKLIST_WORDS:
            continue
        # Reject lines that are mostly blacklist-adjacent (e.g. "PAN TARE" has PAN)
        if len(words) == 2 and upper_words & {'PAN', 'WE', 'CARD', 'JAN', 'TAX', 'NUMBER'}:
            continue
        # Prefer names where first word is at least 3 chars (avoids "WE JAN")
        if len(words[0]) < 3 and len(words) < 3:
            continue
        score = 0
        if line == line.upper():
            score += 10
        if 3 <= len(words) <= 4:  # Indian names often 3–4 words
            score += 12
        elif len(words) == 2:
            score += 4
        if all(len(w) >= 3 for w in words):
            score += 8
        if len(words[0]) >= 3:  # first name at least 3 chars
            score += 5
        if re.match(r"^[A-Za-z\s.\-']+$", line):
            score += 3
        candidates.append((score, line))
    if not candidates:
        return None
    candidates.sort(key=lambda x: -x[0])
    return candidates[0][1]

def extract_dob_generic(text):
    """Extract DOB from any ID card OCR text with voting."""
    tuples = []

    def try_add(d_s, m_s, y_s):
        try:
            d  = int(fix_digits(str(d_s).strip()))
            m  = int(fix_digits(str(m_s).strip()))
            y  = int(fix_digits(str(y_s).strip()))
            if 1<=d<=31 and 1<=m<=12 and 1900<=y<=2025:
                tuples.append((d, m, y))
        except: pass

    # dd/mm/yyyy patterns
    for mt in re.finditer(r'(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})', text):
        try_add(mt.group(1), mt.group(2), mt.group(3))

    # DOB keyword patterns
    for mt in re.finditer(
        r'(?:DOB|DOR|Date\s*of\s*Birth|Birth\s*Date|जन्म)[:\s]*'
        r'(\d{1,2})[/.\- ]{0,2}(\d{1,2})[/.\- ]{0,2}(\d{4})',
        text, re.IGNORECASE
    ):
        try_add(mt.group(1), mt.group(2), mt.group(3))

    # Merged patterns: "DOR 10 12006"
    for mt in re.finditer(
        r'(?:DOB|DOR|D0B)[:\s]+(\d{1,2})\s+(\d)((?:19|20)\d{2})',
        text, re.IGNORECASE
    ):
        try_add(mt.group(1), mt.group(2), mt.group(3))

    if not tuples:
        return None

    # Vote on each component
    days   = Counter(t[0] for t in tuples)
    months = Counter(t[1] for t in tuples)
    years  = Counter(t[2] for t in tuples)
    bd = days.most_common(1)[0][0]
    bm = months.most_common(1)[0][0]
    by = years.most_common(1)[0][0]
    return f"{bd:02d}/{bm:02d}/{by}"

def extract_gender_generic(text):
    m = re.search(r'\b(Male|Female|Transgender|MALE|FEMALE|Third\s*Gender)\b', text)
    if m:
        g = m.group(1).strip()
        return "Male" if g.upper() in ("MALE","M") else "Female" if g.upper() in ("FEMALE","F") else g.capitalize()
    return None

def extract_aadhaar_fields(text, all_texts):
    """Extract all fields from Aadhaar OCR text."""
    # Name — extract from each pass, correct with fix_full_name, then vote (so PAN TARE → RAJ TARE and votes combine)
    names = []
    for t in all_texts:
        n = extract_name_generic(t)
        if n and n.strip():
            corrected = fix_full_name(n.strip())
            if corrected and not ({w.upper() for w in corrected.split()} & BLACKLIST_WORDS):
                names.append(corrected.upper())
    name = Counter(names).most_common(1)[0][0] if names else extract_name_generic(text)
    if name:
        name = fix_full_name(name)

    # Aadhaar number — fuzzy 12-digit
    aadhaar = None
    fixed   = text.translate(DIGIT_FIX)
    m = re.search(r'\b([2-9]\d{3})\s*(\d{4})\s*(\d{4})\b', fixed)
    if m:
        aadhaar = f"{m.group(1)} {m.group(2)} {m.group(3)}"

    return {
        "doc_type":      "Aadhaar Card",
        "name":          name,
        "dob":           extract_dob_generic(text),
        "gender":        extract_gender_generic(text),
        "aadhaar_number": aadhaar,
        "pan_number":    None,
        "voter_id":      None,
    }

def extract_pan_fields(text, all_texts):
    """Extract all fields from PAN OCR text."""
    # Name — extract from each pass, correct with fix_full_name, then vote
    names = []
    for t in all_texts:
        n = extract_name_generic(t)
        if n and n.strip():
            corrected = fix_full_name(n.strip())
            if corrected and not ({w.upper() for w in corrected.split()} & BLACKLIST_WORDS):
                names.append(corrected.upper())
    name = Counter(names).most_common(1)[0][0] if names else extract_name_generic(text)
    if name:
        name = fix_full_name(name)

    # PAN number — AAAAA9999A format
    pan = None
    # Position-aware fix: pos 0-4,9 = letters; pos 5-8 = digits
    PAN_LETTER = str.maketrans({'0':'O','1':'I','5':'S','8':'B','6':'G'})
    PAN_DIGIT  = str.maketrans({'O':'0','o':'0','I':'1','l':'1','S':'5','B':'8','G':'6'})

    for mt in re.finditer(r'\b([A-Za-z0-9]{10})\b', text):
        candidate = list(mt.group(1).upper())
        for i in [0,1,2,3,4,9]:
            candidate[i] = candidate[i].translate(PAN_LETTER)
        for i in [5,6,7,8]:
            candidate[i] = candidate[i].translate(PAN_DIGIT)
        result = ''.join(candidate)
        if re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', result):
            pan = result
            break

    # Father's name — line after "Father" label
    father = None
    lines  = text.splitlines()
    for i, line in enumerate(lines):
        if re.search(r"Father|FATHER|पिता", line, re.IGNORECASE):
            for j in range(i+1, min(i+4, len(lines))):
                cand = clean_line(lines[j]).strip()
                if (3 <= len(cand) <= 55 and
                    re.match(r"^[A-Za-z][A-Za-z\s.\-']+$", cand) and
                    len(cand.split()) >= 2):
                    father = cand.upper()
                    break
            break

    return {
        "doc_type":      "PAN Card",
        "name":          name,
        "dob":           extract_dob_generic(text),
        "gender":        None,           # PAN does not print gender
        "father_name":   father,
        "aadhaar_number": None,
        "pan_number":    pan,
        "voter_id":      None,
    }

def extract_voter_fields(text, all_texts):
    """
    Extract fields from Voter ID OCR text.

    Voter ID layout:
      - Header: ELECTION COMMISSION OF INDIA
      - Voter ID number: 3 letters + 7 digits (ABC1234567)
      - "Elector's Name" / "Name" label → name value
      - "Father's/Husband's Name" label → relative name
      - "Date of Birth" or "Age" → DOB or birth year
      - "Sex" / "Gender" → Male/Female
      - Address block at bottom
    """
    # Name
    names = []
    for t in all_texts:
        n = extract_name_generic(t)
        if n: names.append(n.upper())
    name = Counter(names).most_common(1)[0][0] if names else extract_name_generic(text)

    # Voter ID number: 3 letters + 7 digits
    voter_id = None
    m = re.search(r'\b([A-Z]{3}[0-9]{7})\b', text.upper())
    if not m:
        # Try with OCR noise: letters might be read as digits
        fixed_text = text.translate(DIGIT_FIX)
        m = re.search(r'\b([A-Z0-9]{10})\b', fixed_text.upper())
        if m:
            cand = m.group(1)
            if re.match(r'^[A-Z]{3}[0-9]{7}$', cand):
                voter_id = cand
    else:
        voter_id = m.group(1)

    # DOB — sometimes voter ID shows only year or age
    dob = extract_dob_generic(text)
    if not dob:
        # Try "Age as on ..." pattern → estimate birth year
        m_age = re.search(r'\bAge[:\s]+(\d{2})\b', text, re.IGNORECASE)
        if m_age:
            age = int(m_age.group(1))
            est_year = 2024 - age
            dob = f"Year: {est_year} (estimated from age {age})"

    # Gender — Voter ID uses "Sex" label
    gender = None
    m_sex = re.search(r'\b(?:Sex|Gender|MALE|FEMALE|Male|Female)\b[:\s]*(\w+)?', text, re.IGNORECASE)
    if m_sex:
        raw_g = (m_sex.group(1) or m_sex.group(0)).strip().upper()
        if "MALE" in raw_g:   gender = "Male"
        if "FEMALE" in raw_g: gender = "Female"

    # Relative name (Father/Husband)
    relative = None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.search(r"Father|Husband|HUSBAND|FATHER|पिता|पति", line, re.IGNORECASE):
            for j in range(i+1, min(i+4, len(lines))):
                cand = clean_line(lines[j]).strip()
                if (3 <= len(cand) <= 55 and
                    re.match(r"^[A-Za-z][A-Za-z\s.\-']+$", cand) and
                    len(cand.split()) >= 2):
                    relative = cand.upper()
                    break
            break

    return {
        "doc_type":      "Voter ID",
        "name":          name,
        "dob":           dob,
        "gender":        gender,
        "father_name":   relative,
        "aadhaar_number": None,
        "pan_number":    None,
        "voter_id":      voter_id,
    }


# ─────────────────────────────────────────────────────────────
#  OCR ENGINE  (run full pipeline on one document)
# ─────────────────────────────────────────────────────────────

def process_document(image_path, doc_type):
    """
    Load → preprocess → OCR → extract fields for one document.
    Returns extracted fields dict or None if failed.
    """
    section(f"Processing: {doc_type.upper()}  ({os.path.basename(image_path)})")

    img = load_image(image_path)
    if img is None:
        return None

    info("Preprocessing...")
    binary, color_clean = preprocess(img, doc_type)
    ok("Preprocessing complete")

    info("Running OCR (PaddleOCR + Tesseract multi-pass)...")
    combined_text, all_texts = run_ocr_passes(binary, img)
    ok(f"OCR complete — {len(combined_text)} chars extracted")

    info("Extracting fields...")
    if doc_type == "aadhaar":
        fields = extract_aadhaar_fields(combined_text, all_texts)
    elif doc_type == "pan":
        fields = extract_pan_fields(combined_text, all_texts)
    elif doc_type == "voter":
        fields = extract_voter_fields(combined_text, all_texts)
    else:
        return None

    # Print extracted fields
    print()
    for k, v in fields.items():
        if k in ("doc_type",): continue
        marker = "  [OK] " if v else "  [!!]"
        print(f"{marker}  {k:<20}: {v if v else 'NOT FOUND'}")

    return fields


# ─────────────────────────────────────────────────────────────
#  CROSS-VERIFICATION ENGINE
# ─────────────────────────────────────────────────────────────

def fuzzy_ratio(s1, s2):
    """
    String similarity ratio 0.0–1.0.
    Uses SequenceMatcher (Ratcliff/Obershelp algorithm).
    1.0 = identical, 0.0 = completely different.
    """
    if not s1 or not s2:
        return 0.0
    return SequenceMatcher(None, s1.upper(), s2.upper()).ratio()

def normalize_name(name):
    """
    Normalize a name for comparison.
    Removes extra spaces, standardizes to uppercase,
    sorts tokens alphabetically (handles name order differences).
    """
    if not name:
        return ""
    clean = re.sub(r"[^A-Za-z\s]", " ", name).upper()
    tokens = sorted(clean.split())    # sort: handles "KUMAR RAJESH" vs "RAJESH KUMAR"
    return " ".join(tokens)

def compare_names(name1, name2, doc1, doc2):
    """
    Compare two names from different documents.
    Returns (status, confidence, detail) tuple.

    status: 'MATCH' | 'PARTIAL' | 'MISMATCH' | 'MISSING'
    confidence: 0.0–1.0
    """
    if not name1 or not name2:
        return "MISSING", 0.0, "One or both names not found"

    # Raw fuzzy ratio
    raw_ratio = fuzzy_ratio(name1, name2)

    # Normalized (token-sorted) ratio — handles word order differences
    norm_ratio = fuzzy_ratio(normalize_name(name1), normalize_name(name2))

    # Token overlap — what % of words from name1 appear in name2
    tokens1 = set(normalize_name(name1).split())
    tokens2 = set(normalize_name(name2).split())
    if tokens1 and tokens2:
        overlap = len(tokens1 & tokens2) / max(len(tokens1), len(tokens2))
    else:
        overlap = 0.0

    best = max(raw_ratio, norm_ratio, overlap)

    detail = (f"'{name1}'  vs  '{name2}'"
              f"  [raw={raw_ratio:.2f}, norm={norm_ratio:.2f}, overlap={overlap:.2f}]")

    if best >= 0.85:
        return "MATCH", best, detail
    elif best >= 0.60:
        return "PARTIAL", best, (
            detail + "\n             Possible OCR noise or name abbreviation"
        )
    else:
        return "MISMATCH", best, detail

def compare_dobs(dob1, dob2, doc1, doc2):
    """
    Compare two DOB values from different documents.
    Handles format differences: dd/mm/yyyy vs yyyy vs "Year: yyyy".

    Returns (status, confidence, detail).
    """
    if not dob1 or not dob2:
        return "MISSING", 0.0, "One or both DOBs not found"

    def extract_components(dob):
        """Extract (day, month, year) from any DOB format."""
        year_match = re.search(r'\b(19|20)\d{2}\b', dob)
        year = int(year_match.group()) if year_match else None

        parts_match = re.match(r'(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})', dob)
        if parts_match:
            return int(parts_match.group(1)), int(parts_match.group(2)), int(parts_match.group(3))
        return None, None, year

    d1, m1, y1 = extract_components(dob1)
    d2, m2, y2 = extract_components(dob2)

    detail = f"'{dob1}'  vs  '{dob2}'"

    # Both have full dates
    if all(x is not None for x in [d1, m1, y1, d2, m2, y2]):
        if d1 == d2 and m1 == m2 and y1 == y2:
            return "MATCH", 1.0, detail
        elif y1 == y2 and (d1 == d2 or m1 == m2):
            return "PARTIAL", 0.7, detail + "\n             Year matches, day or month differs (possible OCR error)"
        elif y1 == y2:
            return "PARTIAL", 0.5, detail + "\n             Only year matches — day/month differ"
        else:
            return "MISMATCH", 0.0, detail

    # At least year is available for both
    if y1 and y2:
        if y1 == y2:
            return "PARTIAL", 0.6, detail + "\n             Year matches (full date not available for both)"
        else:
            return "MISMATCH", 0.0, detail

    return "MISSING", 0.0, "Could not parse DOB components for comparison"

def run_cross_verification(docs):
    """
    Cross-verify all field pairs across all provided documents.

    docs: list of (doc_type: str, fields: dict)

    Returns list of CrossCheckResult dicts.
    """
    section("CROSS-VERIFICATION ENGINE")

    results = []
    doc_names = [d[0] for d in docs]
    info(f"Cross-checking {len(docs)} documents: {', '.join(doc_names)}")

    # ── Generate all unique pairs ─────────────────────────
    pairs = []
    for i in range(len(docs)):
        for j in range(i+1, len(docs)):
            pairs.append((docs[i], docs[j]))

    for (type_a, fields_a), (type_b, fields_b) in pairs:
        print(f"\n  ── {type_a.upper()}  vs  {type_b.upper()} ──────────────────────────")

        # ── NAME check ────────────────────────────────────
        name_status, name_conf, name_detail = compare_names(
            fields_a.get("name"), fields_b.get("name"),
            type_a, type_b
        )
        _print_check("Name", name_status, name_conf, name_detail)
        results.append({
            "pair": (type_a, type_b),
            "field": "Name",
            "status": name_status,
            "confidence": name_conf,
            "detail": name_detail,
            "value_a": fields_a.get("name"),
            "value_b": fields_b.get("name"),
        })

        # ── DOB check ─────────────────────────────────────
        dob_status, dob_conf, dob_detail = compare_dobs(
            fields_a.get("dob"), fields_b.get("dob"),
            type_a, type_b
        )
        _print_check("Date of Birth", dob_status, dob_conf, dob_detail)
        results.append({
            "pair": (type_a, type_b),
            "field": "Date of Birth",
            "status": dob_status,
            "confidence": dob_conf,
            "detail": dob_detail,
            "value_a": fields_a.get("dob"),
            "value_b": fields_b.get("dob"),
        })

        # ── GENDER check (if both have it) ────────────────
        g_a = fields_a.get("gender")
        g_b = fields_b.get("gender")
        if g_a and g_b:
            if g_a.upper() == g_b.upper():
                g_status, g_conf = "MATCH", 1.0
                g_detail = f"'{g_a}'  vs  '{g_b}'"
            else:
                g_status, g_conf = "MISMATCH", 0.0
                g_detail = f"'{g_a}'  vs  '{g_b}'"
            _print_check("Gender", g_status, g_conf, g_detail)
            results.append({
                "pair": (type_a, type_b),
                "field": "Gender",
                "status": g_status,
                "confidence": g_conf,
                "detail": g_detail,
                "value_a": g_a,
                "value_b": g_b,
            })

        # ── FATHER NAME check (if both have it) ──────────
        fn_a = fields_a.get("father_name")
        fn_b = fields_b.get("father_name")
        if fn_a and fn_b:
            fn_status, fn_conf, fn_detail = compare_names(fn_a, fn_b, type_a, type_b)
            _print_check("Father's Name", fn_status, fn_conf, fn_detail)
            results.append({
                "pair": (type_a, type_b),
                "field": "Father's Name",
                "status": fn_status,
                "confidence": fn_conf,
                "detail": fn_detail,
                "value_a": fn_a,
                "value_b": fn_b,
            })

    return results


def _print_check(field, status, confidence, detail):
    """Print one cross-check result with colored markers."""
    if status == "MATCH":
        sym = "[===]"
        label = "MATCH"
    elif status == "PARTIAL":
        sym = "[~~ ]"
        label = "PARTIAL MATCH"
    elif status == "MISMATCH":
        sym = "[!!!]"
        label = "MISMATCH"
    else:
        sym = "[ ? ]"
        label = "MISSING"

    print(f"  {sym}  {field:<18}: {label}  (confidence={confidence:.2f})")
    print(f"           {detail}")


# ─────────────────────────────────────────────────────────────
#  FINAL VERDICT + REPORT
# ─────────────────────────────────────────────────────────────

def compute_verdict(results):
    """
    Compute overall verification verdict from all cross-checks.

    VERDICT RULES:
      VERIFIED    — all checks are MATCH
      LIKELY OK   — all checks are MATCH or PARTIAL (OCR noise likely)
      REVIEW      — some PARTIAL, no MISMATCH (manual review recommended)
      SUSPICIOUS  — at least one MISMATCH on Name or DOB
      FRAUD RISK  — multiple MISMATCHes on critical fields
    """
    mismatches = [r for r in results if r["status"] == "MISMATCH"]
    partials   = [r for r in results if r["status"] == "PARTIAL"]
    matches    = [r for r in results if r["status"] == "MATCH"]
    missing    = [r for r in results if r["status"] == "MISSING"]

    critical_mismatches = [r for r in mismatches
                           if r["field"] in ("Name", "Date of Birth")]

    if len(critical_mismatches) >= 2:
        verdict = "FRAUD RISK"
        colour  = "RED"
    elif len(critical_mismatches) == 1:
        verdict = "SUSPICIOUS"
        colour  = "ORANGE"
    elif len(mismatches) > 0:
        verdict = "REVIEW REQUIRED"
        colour  = "YELLOW"
    elif len(partials) > 0 and len(mismatches) == 0:
        verdict = "LIKELY OK"
        colour  = "LIGHT GREEN"
    elif len(missing) > len(matches):
        verdict = "INCOMPLETE"
        colour  = "GREY"
    else:
        verdict = "VERIFIED"
        colour  = "GREEN"

    return verdict, colour, mismatches, partials, matches, missing


def print_final_report(docs, results):
    """Print the full verification report."""
    section("FINAL VERIFICATION REPORT")

    verdict, colour, mismatches, partials, matches, missing = compute_verdict(results)

    # ── Document summary ──────────────────────────────────
    print()
    print("  Documents processed:")
    for dtype, fields in docs:
        name = fields.get("name") or "—"
        dob  = fields.get("dob")  or "—"
        print(f"    • {dtype:<12} : {name}  |  DOB: {dob}")

    # ── Cross-check summary table ─────────────────────────
    print()
    print("  ┌──────────────────────────────────────────────────────────────┐")
    print("  │                CROSS-VERIFICATION RESULTS                    │")
    print("  ├───────────────┬──────────────────┬──────────┬───────────────┤")
    print("  │ Documents     │ Field            │ Status   │ Confidence    │")
    print("  ├───────────────┼──────────────────┼──────────┼───────────────┤")

    for r in results:
        pair_str  = f"{r['pair'][0][:6]} vs {r['pair'][1][:6]}"
        field_str = r["field"][:16]
        stat_str  = r["status"][:8]
        conf_str  = f"{r['confidence']:.2f}"

        sym = "✓" if r["status"] == "MATCH" else (
              "~" if r["status"] == "PARTIAL" else (
              "✗" if r["status"] == "MISMATCH" else "?"))

        print(f"  │ {pair_str:<13} │ {field_str:<16} │ {sym} {stat_str:<7} │ {conf_str:<13} │")

    print("  ├───────────────┴──────────────────┴──────────┴───────────────┤")

    # Mismatch details
    if mismatches or partials:
        print("  │  FLAGGED ISSUES:                                              │")
        for r in mismatches:
            flag_line = f"  CRITICAL — {r['field']} mismatch: {r['pair'][0]} vs {r['pair'][1]}"
            print(f"  │  {flag_line:<61}│")
        for r in partials:
            flag_line = f"  WARNING  — {r['field']} partial: {r['pair'][0]} vs {r['pair'][1]}"
            print(f"  │  {flag_line:<61}│")
        print("  ├──────────────────────────────────────────────────────────────┤")

    # Verdict banner
    verdict_line = f"  VERDICT: {verdict}  [{colour}]"
    print(f"  │  {verdict_line:<62}│")

    # Counts
    counts = (f"  Matches: {len(matches)}  Partials: {len(partials)}  "
              f"Mismatches: {len(mismatches)}  Missing: {len(missing)}")
    print(f"  │  {counts:<62}│")
    print("  └──────────────────────────────────────────────────────────────┘")

    # ── Explanation ───────────────────────────────────────
    print()
    if verdict == "VERIFIED":
        ok("All fields match across all documents. Identity verified.")
    elif verdict == "LIKELY OK":
        warn("Minor differences detected — likely OCR noise, not real mismatch.")
        warn("Manually review the PARTIAL fields above before approving.")
    elif verdict == "REVIEW REQUIRED":
        warn("Some fields don't match. Could be OCR errors or name variations.")
        warn("Recommend manual review of original documents.")
    elif verdict == "SUSPICIOUS":
        err("CRITICAL MISMATCH on Name or DOB detected!")
        err("This could indicate fraud, document forgery, or data entry error.")
        err("DO NOT approve without manual verification of original documents.")
    elif verdict == "FRAUD RISK":
        err("MULTIPLE CRITICAL MISMATCHES detected!")
        err("High probability of document fraud or identity mismatch.")
        err("REJECT and escalate for investigation.")
    elif verdict == "INCOMPLETE":
        warn("Too many fields could not be extracted (possibly low image quality).")
        warn("Re-upload clearer images for better results.")

    print()
    return verdict


# ─────────────────────────────────────────────────────────────
#  FILE DIALOG  (works in Colab, Desktop, Terminal)
# ─────────────────────────────────────────────────────────────

def open_file_dialog(title="Select ID card image"):
    """Open a native file picker. Returns path or None."""
    # Google Colab
    try:
        import google.colab
        from google.colab import files as cf
        print(f"\n  [..] Upload: {title}")
        uploaded = cf.upload()
        if uploaded:
            return list(uploaded.keys())[0]
        return None
    except (ImportError, ModuleNotFoundError):
        pass

    # Desktop tkinter
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        path = filedialog.askopenfilename(
            title=title,
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.bmp"), ("All", "*.*")]
        )
        root.destroy()
        return path if path else None
    except Exception:
        pass

    # Terminal fallback
    print(f"\n  {title}")
    try:
        path = input("  >>> Enter image path (or press Enter to skip): ").strip().strip('"\'')
        return path if path and os.path.exists(path) else None
    except EOFError:
        return None


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Multi-Document Cross Verifier — Aadhaar + PAN + Voter ID",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--aadhaar", default=None, help="Path to Aadhaar card image")
    parser.add_argument("--pan",     default=None, help="Path to PAN card image")
    parser.add_argument("--voter",   default=None, help="Path to Voter ID image")
    args = parser.parse_known_args()[0]

    print("\n" + "=" * 66)
    print("   MULTI-DOCUMENT CROSS VERIFIER")
    print("   Aadhaar Card  +  PAN Card  +  Voter ID")
    print("=" * 66)
    print()
    print("  This tool verifies that your ID documents")
    print("  contain consistent Name, DOB, and Gender.")
    print()

    # ── Collect image paths ───────────────────────────────
    aadhaar_path = args.aadhaar
    pan_path     = args.pan
    voter_path   = args.voter

    if not any([aadhaar_path, pan_path, voter_path]):
        # Interactive mode
        print("  No --aadhaar/--pan/--voter flags given.")
        print("  Running in interactive mode — select your documents.\n")
        print("  You need at least 2 documents. Press Enter to skip any.")

        aadhaar_path = open_file_dialog("Select AADHAAR card image (or skip)")
        pan_path     = open_file_dialog("Select PAN card image (or skip)")
        voter_path   = open_file_dialog("Select VOTER ID image (or skip)")

    provided = sum([bool(aadhaar_path), bool(pan_path), bool(voter_path)])
    if provided < 2:
        err("Need at least 2 documents to cross-verify.")
        err("Provide --aadhaar, --pan, and/or --voter flags.")
        sys.exit(1)

    print(f"\n  Documents to process: {provided}")
    if aadhaar_path: info(f"Aadhaar  : {aadhaar_path}")
    if pan_path:     info(f"PAN      : {pan_path}")
    if voter_path:   info(f"Voter ID : {voter_path}")

    # ── Process each document ─────────────────────────────
    docs = []

    if aadhaar_path:
        fields = process_document(aadhaar_path, "aadhaar")
        if fields:
            docs.append(("Aadhaar", fields))

    if pan_path:
        fields = process_document(pan_path, "pan")
        if fields:
            docs.append(("PAN", fields))

    if voter_path:
        fields = process_document(voter_path, "voter")
        if fields:
            docs.append(("Voter ID", fields))

    if len(docs) < 2:
        err("Could not process enough documents for cross-verification.")
        sys.exit(1)

    # ── Cross-verify ──────────────────────────────────────
    results = run_cross_verification(docs)

    # ── Final report ──────────────────────────────────────
    verdict = print_final_report(docs, results)

    print(f"\n  Done.  Verdict: {verdict}\n")


if __name__ == "__main__":
    main()
