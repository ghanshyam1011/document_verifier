"""
OCR result confidence scorer — used for confidence-gated super resolution retry.
"""


def ocr_confidence_score(fields):
    """
    Score how complete an OCR result is (0.0 to 1.0).
    Used to decide whether to retry with super resolution.
    Each found field adds points; name and key ID number weighted higher.
    """
    score = 0
    max_pts = 0

    checks = [
        ("name", 2),
        ("dob", 1),
        ("gender", 1),
        ("aadhaar_number", 3),
        ("pan_number", 3),
        ("father_name", 1),
    ]
    for key, pts in checks:
        max_pts += pts
        if fields.get(key):
            score += pts

    return round(score / max_pts, 3) if max_pts > 0 else 0.0


def name_confidence(name, all_candidates=None):
    """
    Optional: score how confident we are that a name is correct.
    all_candidates: list of name strings from different OCR passes for voting.
    Returns float 0.0–1.0 (placeholder; can be extended with length/pattern checks).
    """
    if not name or len(name.strip()) < 2:
        return 0.0
    if all_candidates and name in all_candidates:
        count = sum(1 for c in all_candidates if c and c.upper() == name.upper())
        return min(1.0, 0.5 + 0.5 * (count / max(len(all_candidates), 1)))
    return 0.7
