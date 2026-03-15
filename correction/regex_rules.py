"""
DIGIT_FIX, NAME_WORD_FIXES tables and fix functions for post-OCR correction.
"""

import re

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
NAME_WORD_FIXES = [
    (r'GHANSHVAN$', 'GHANSHYAM'),
    (r'GHANSHYAM$', 'GHANSHYAM'),
    (r'KUMAWAT$', 'KUMAVAT'),
    (r'ARAN$', 'ARAM'),
    (r'ARN$', 'ARM'),
    (r'RAN$', 'RAM'),
    (r'rn', 'm'),
    (r'RN', 'M'),
    (r'([A-Z]{3,})VAN$', lambda m: m.group(1) + 'YAM'),
    (r'([A-Z]{3,})AN$', lambda m: m.group(1) + 'AM'),
]


def fix_digit_string(s):
    """Fix OCR errors in a string that should be all digits."""
    return s.translate(DIGIT_FIX)


def fix_name_chars(word):
    """Fix character-level substitutions in a name word."""
    return ''.join(NAME_CHAR_FIX.get(ch, ch) for ch in word)


def fix_name_word(word):
    """Apply word-level pattern fixes for common Indian name OCR errors."""
    w = word.upper()
    w = fix_name_chars(w)
    for pattern, replacement in NAME_WORD_FIXES:
        if callable(replacement):
            w = re.sub(pattern, replacement, w)
        else:
            w = re.sub(pattern, replacement, w)
    return w


def clean_line(line):
    """Strip common Tesseract noise chars from a line."""
    line = re.sub(r"^[\s|'`~.\-_\\/(]+", "", line)
    line = re.sub(r"[\s|'`~.\-_\\/)]+$", "", line)
    return line.strip()


def correct_dob(dob):
    """Fix OCR character errors in a single DOB string. Returns dd/mm/yyyy or original."""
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
    if not (1900 <= y <= 2025):
        return dob
    if m > 12 and 1 <= d <= 12:
        d, m = m, d
    if 1 <= d <= 31 and 1 <= m <= 12 and 1900 <= y <= 2025:
        return f"{d:02d}/{m:02d}/{y}"
    return dob


def _try_add_tuples(results, d_s, m_s, y_s):
    try:
        d = int(fix_digit_string(str(d_s).strip()))
        m = int(fix_digit_string(str(m_s).strip()))
        y = int(fix_digit_string(str(y_s).strip()))
        if 1 <= d <= 31 and 1 <= m <= 12 and 1900 <= y <= 2025:
            results.append((d, m, y))
        elif 1 <= m <= 31 and 1 <= d <= 12 and 1900 <= y <= 2025:
            results.append((m, d, y))
    except (ValueError, TypeError):
        pass


def extract_dob_tuples(text):
    """
    Extract ALL (day, month, year) tuples from text for voting.
    Handles DOB keyword, dd/mm/yyyy, merged month+year patterns.
    """
    tuples = []

    for mt in re.finditer(r'(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})', text):
        _try_add_tuples(tuples, mt.group(1), mt.group(2), mt.group(3))

    m = re.search(
        r'(?:DOB|DOR|D0B|D08|Date\s*of\s*Birth)[:\s]*'
        r'(\d{1,2})[/.\- ]{0,2}(\d{1,2})[/.\- ]{0,2}(\d{4})',
        text, re.IGNORECASE)
    if m:
        _try_add_tuples(tuples, m.group(1), m.group(2), m.group(3))

    m = re.search(
        r'(?:DOB|DOR|D0B|D08)[:\s]+(\d{1,2})\s+(\d)((?:19|20)\d{2})',
        text, re.IGNORECASE)
    if m:
        _try_add_tuples(tuples, m.group(1), m.group(2), m.group(3))

    m = re.search(
        r'(?:DOB|DOR|D0B|D08)[:\s]*([\d/ .\-]{4,20})',
        text, re.IGNORECASE)
    if m:
        raw = m.group(1)
        clusters = [fix_digit_string(c) for c in re.findall(r'\d+', raw)]
        if len(clusters) >= 3:
            _try_add_tuples(tuples, clusters[0], clusters[1], clusters[2])
        if len(clusters) >= 2 and len(clusters[1]) == 5:
            _try_add_tuples(tuples, clusters[0], clusters[1][0], clusters[1][1:])
        if len(clusters) == 2 and len(clusters[1]) == 6:
            _try_add_tuples(tuples, clusters[0], clusters[1][:2], clusters[1][2:])

    seen = set()
    result = []
    for t in tuples:
        if t not in seen:
            seen.add(t)
            result.append(t)
    return result
