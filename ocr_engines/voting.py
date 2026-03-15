"""
Cross-pass DOB and name voting logic.
Uses extract_dob_tuples from correction.regex_rules (or caller provides tuples).
"""

from collections import Counter


def collect_all_dobs(all_pass_texts, extract_dob_tuples_fn, log_callback=None):
    """
    Collect ALL (day, month, year) tuples from every OCR pass.
    extract_dob_tuples_fn(text) -> list of (d, m, y).
    """
    all_tuples = []
    for i, t in enumerate(all_pass_texts):
        found = extract_dob_tuples_fn(t)
        if found and log_callback:
            log_callback(f"Pass {i+1} DOB tuples: {found}")
        all_tuples.extend(found)
    return all_tuples


def vote_dob_digit_by_digit(all_tuples, log_callback=None):
    """
    Vote on day, month, year independently. Returns dd/mm/yyyy or None.
    """
    if not all_tuples:
        return None

    days = [t[0] for t in all_tuples]
    months = [t[1] for t in all_tuples]
    years = [t[2] for t in all_tuples]

    day_votes = Counter(days)
    month_votes = Counter(months)
    year_votes = Counter(years)

    best_day = day_votes.most_common(1)[0][0]
    best_month = month_votes.most_common(1)[0][0]
    best_year = year_votes.most_common(1)[0][0]

    if log_callback:
        log_callback(f"Day votes: {dict(day_votes)} -> {best_day}")
        log_callback(f"Month votes: {dict(month_votes)} -> {best_month}")
        log_callback(f"Year votes: {dict(year_votes)} -> {best_year}")

    if 1 <= best_day <= 31 and 1 <= best_month <= 12 and 1900 <= best_year <= 2025:
        return f"{best_day:02d}/{best_month:02d}/{best_year}"
    return None


def majority_vote_string(candidates):
    """
    Given multiple OCR readings of the same string, pick the most common character per position.
    Returns best reconstructed string or longest if no consensus.
    """
    candidates = [c for c in candidates if c and len(c) > 0]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    freq = Counter(candidates)
    most_common, count = freq.most_common(1)[0]
    if count > 1:
        return most_common

    same_len = [c for c in candidates if len(c) == len(candidates[0])]
    if len(same_len) >= 2:
        result = []
        for pos in range(len(same_len[0])):
            chars = [s[pos] for s in same_len]
            result.append(Counter(chars).most_common(1)[0][0])
        return ''.join(result)

    return max(candidates, key=len)


def correct_name(original_name, all_pass_texts, extract_name_fn, fix_name_word_fn):
    """
    Correct name using cross-pass voting: extract name from each pass,
    apply fix_name_word to each, then majority_vote_string.
    extract_name_fn(text) -> name or None; fix_name_word_fn(word) -> str.
    """
    candidates = []
    for t in all_pass_texts:
        n = extract_name_fn(t)
        if n and n.strip():
            candidates.append(fix_name_word_fn(n.strip()))
    if not candidates:
        return original_name or ""
    voted = majority_vote_string(candidates)
    return voted if voted else (original_name or "")
