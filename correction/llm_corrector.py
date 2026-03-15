"""
LLM-based OCR correction: Groq/OpenAI API + local flan-t5 fallback.
"""

import os
import re
import json


def llm_correct_api(fields, api_key=None, model="gpt-3.5-turbo", log_callback=None):
    """
    API-based LLM correction (OpenAI / Groq).
    Returns (corrected_fields_dict, success: bool).
    """
    def info(msg):
        if log_callback:
            log_callback(msg)

    key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY")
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
            model = "llama3-8b-8192"
            info("Using Groq API (free tier)")
        else:
            info("Using OpenAI API")

        client_kwargs = {"api_key": key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)

        fields_str = "\n".join(
            f"  {k}: {v}" for k, v in fields.items()
            if k not in ("issued_by",) and v
        )

        prompt = f"""You are an expert at correcting OCR errors on Indian Aadhaar cards.

The following fields were extracted by OCR and may contain errors:
{fields_str}

Common OCR errors on Indian IDs:
- Names: Y→V (GHANSHYAM→GHANSHVAN), rn→m, 0→O
- Dates: 1→l, 0→O, 5→S, month/day confusion
- Aadhaar: O→0, l→1, S→5

Return ONLY a JSON object with corrected values. Keep null for missing fields.
Correct Indian name patterns and fix obvious OCR mistakes."""

        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.1,
        )

        raw = response.choices[0].message.content.strip()
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if json_match:
            corrections = json.loads(json_match.group())
            corrected = dict(fields)
            for key, val in corrections.items():
                if val and key in fields and val != fields.get(key):
                    corrected[key] = val
            return corrected, True
    except Exception as e:
        if log_callback:
            log_callback(f"LLM API correction failed: {e}")
    return fields, False


def llm_correct_local(fields, log_callback=None):
    """
    Local LLM correction using google/flan-t5-small.
    Returns (corrected_fields_dict, success: bool).
    """
    def info(msg):
        if log_callback:
            log_callback(msg)

    try:
        from transformers import pipeline
    except ImportError:
        return fields, False

    try:
        info("Loading local LLM (google/flan-t5-small, ~80MB)...")
        corrector = pipeline(
            "text2text-generation",
            model="google/flan-t5-small",
            device=-1,
            max_new_tokens=60,
        )

        corrected = dict(fields)

        name = fields.get("name")
        if name:
            prompt = (
                f"Fix OCR errors in this Indian person name. "
                f"Return only the corrected name, nothing else. Name: {name}"
            )
            result = corrector(prompt)[0]["generated_text"].strip()
            if (result and len(result) > 3 and
                    result.replace(" ", "").replace(".", "").isalpha() and
                    len(result.split()) >= 2):
                corrected["name"] = result.upper()

        dob = fields.get("dob")
        if dob and ("?" in dob or len(dob) < 8):
            prompt = (
                f"Fix this Indian Aadhaar card date of birth (format DD/MM/YYYY). "
                f"Return only the corrected date. Date: {dob}"
            )
            result = corrector(prompt)[0]["generated_text"].strip()
            if re.match(r'\d{2}/\d{2}/\d{4}', result):
                corrected["dob"] = result

        return corrected, True
    except Exception as e:
        if log_callback:
            log_callback(f"Local LLM correction failed: {e}")
        return fields, False


def llm_correct_fields_anthropic(raw_ocr_text, fields, doc_type="aadhaar", api_key=None, log_callback=None):
    """
    Anthropic Claude API correction. Returns corrected fields dict.
    """
    def info(msg):
        if log_callback:
            log_callback(msg)

    if not api_key:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return fields

    try:
        import anthropic
    except ImportError:
        return fields

    field_lines = "\n".join(
        f"  {k}: {v}" for k, v in fields.items()
        if k not in ("issued_by",) and v
    )

    if doc_type == "pan":
        field_spec = (
            "pan_number (format: AAAAA9999A),\n"
            "  name, father_name, dob (dd/mm/yyyy)"
        )
    else:
        field_spec = (
            "name, dob (dd/mm/yyyy), gender (Male/Female/Transgender),\n"
            "  aadhaar_number (12 digits with spaces: XXXX XXXX XXXX)"
        )

    prompt = f"""You are an OCR correction expert for Indian ID documents.

Raw OCR text:
---
{raw_ocr_text[:1500]}
---

Extracted fields:
{field_lines}

Correct obvious OCR errors (Indian names, dates, digit/letter confusion).
Return ONLY a valid JSON object: {{ {field_spec} }}
Use null for unknown. Preserve original if already correct."""

    try:
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}]
        )
        raw_response = message.content[0].text.strip()
        clean = raw_response.replace("```json", "").replace("```", "").strip()
        corrected = json.loads(clean)
        for key, new_val in corrected.items():
            if new_val and key in fields and new_val != fields.get(key):
                fields[key] = new_val
        return fields
    except Exception as e:
        if log_callback:
            log_callback(f"Anthropic correction failed: {e}")
        return fields
