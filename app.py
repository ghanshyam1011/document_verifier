"""
Streamlit UI for ID OCR Project.
Upload Aadhaar, PAN, and/or Voter ID images → run OCR and cross-verification → view results.
Run from project root: streamlit run app.py
"""

import io
import os
import sys
import tempfile
from contextlib import redirect_stdout, redirect_stderr

import streamlit as st

# Ensure project root is on path when running streamlit run app.py
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def run_ocr_silent():
    """Context manager to suppress core module print output during OCR."""
    return redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())


def process_uploaded_document(uploaded_file, doc_type: str):
    """Save upload to temp file, run process_document, return fields or None."""
    if uploaded_file is None:
        return None
    suffix = os.path.splitext(uploaded_file.name or "image.jpg")[1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        path = tmp.name
    try:
        from core.multi_doc_verifier import process_document
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            fields = process_document(path, doc_type)
        return fields
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def run_cross_verification_silent(docs):
    """Run cross-verification without printing to stdout."""
    from core.multi_doc_verifier import run_cross_verification
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return run_cross_verification(docs)


def compute_verdict_silent(results):
    """Compute verdict from verification results."""
    from core.multi_doc_verifier import compute_verdict
    return compute_verdict(results)


# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG & STYLING
# ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ID Document Verifier",
    page_icon="🪪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .doc-card {
        padding: 1rem 1.25rem;
        border-radius: 8px;
        background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        margin-bottom: 1rem;
    }
    .verdict-verified { color: #22c55e; font-weight: 700; }
    .verdict-ok { color: #84cc16; font-weight: 600; }
    .verdict-review { color: #eab308; font-weight: 600; }
    .verdict-suspicious { color: #f97316; font-weight: 700; }
    .verdict-fraud { color: #ef4444; font-weight: 700; }
    .verdict-incomplete { color: #94a3b8; font-weight: 600; }
    .status-match { color: #22c55e; }
    .status-partial { color: #eab308; }
    .status-mismatch { color: #ef4444; }
    .status-missing { color: #94a3b8; }
</style>
""", unsafe_allow_html=True)


def main():
    st.title("🪪 ID Document OCR & Verifier")
    st.caption("Upload Aadhaar, PAN, and/or Voter ID images. We'll extract details and cross-verify across documents.")

    # ── Sidebar: file uploads ─────────────────────────────────
    with st.sidebar:
        st.header("Upload documents")
        st.markdown("Upload at least **one** document. For cross-verification, upload **two or more**.")

        aadhaar_file = st.file_uploader(
            "Aadhaar card",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="aadhaar",
            help="Image of Aadhaar card (front)",
        )
        pan_file = st.file_uploader(
            "PAN card",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="pan",
            help="Image of PAN card",
        )
        voter_file = st.file_uploader(
            "Voter ID",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="voter",
            help="Image of Voter ID / EPIC card",
        )

        has_any = aadhaar_file or pan_file or voter_file
        st.divider()
        run_btn = st.button("Run OCR & verification", type="primary", use_container_width=True, disabled=not has_any)
        if not has_any:
            st.info("Upload at least one document to continue.")

    if not run_btn or not has_any:
        # Show placeholder or instructions
        st.info("👈 Upload one or more documents in the sidebar and click **Run OCR & verification**.")
        return

    # ── Process each uploaded document ────────────────────────
    docs = []  # list of (doc_type_label, fields)

    with st.spinner("Processing documents… (OCR can take 30–90 seconds per document)"):
        if aadhaar_file:
            with st.spinner(f"Processing Aadhaar: {aadhaar_file.name}…"):
                fields = process_uploaded_document(aadhaar_file, "aadhaar")
            if fields:
                docs.append(("Aadhaar", fields))
            else:
                st.error(f"Failed to process Aadhaar image: {aadhaar_file.name}")

        if pan_file:
            with st.spinner(f"Processing PAN: {pan_file.name}…"):
                fields = process_uploaded_document(pan_file, "pan")
            if fields:
                docs.append(("PAN", fields))
            else:
                st.error(f"Failed to process PAN image: {pan_file.name}")

        if voter_file:
            with st.spinner(f"Processing Voter ID: {voter_file.name}…"):
                fields = process_uploaded_document(voter_file, "voter")
            if fields:
                docs.append(("Voter ID", fields))
            else:
                st.error(f"Failed to process Voter ID image: {voter_file.name}")

    if not docs:
        st.error("No documents could be processed. Check image format and try again.")
        return

    # ── Display extracted fields per document ──────────────────
    st.header("Extracted details")

    cols = st.columns(min(len(docs), 3))
    for i, (doc_type, fields) in enumerate(docs):
        with cols[i % len(cols)]:
            with st.container():
                st.subheader(f"📄 {doc_type}")
                # Build display dict (skip doc_type key for display)
                display = {k: v or "—" for k, v in fields.items() if k != "doc_type" and v is not None}
                if not display:
                    display = {"(no fields extracted)": "—"}
                for key, value in display.items():
                    if key == "doc_type":
                        continue
                    label = key.replace("_", " ").title()
                    st.text(f"{label}: {value}")
                st.divider()

    # ── Cross-verification (if 2+ docs) ───────────────────────
    if len(docs) >= 2:
        st.header("Cross-verification")
        with st.spinner("Comparing documents…"):
            results = run_cross_verification_silent(docs)

        # Results table
        rows = []
        for r in results:
            pair_str = f"{r['pair'][0]} vs {r['pair'][1]}"
            rows.append({
                "Documents": pair_str,
                "Field": r["field"],
                "Status": r["status"],
                "Confidence": f"{r['confidence']:.2f}",
                "Value A": r.get("value_a") or "—",
                "Value B": r.get("value_b") or "—",
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)

        # Verdict
        verdict, colour, mismatches, partials, matches, missing = compute_verdict_silent(results)

        verdict_class = {
            "VERIFIED": "verdict-verified",
            "LIKELY OK": "verdict-ok",
            "REVIEW REQUIRED": "verdict-review",
            "INCOMPLETE": "verdict-incomplete",
            "SUSPICIOUS": "verdict-suspicious",
            "FRAUD RISK": "verdict-fraud",
        }.get(verdict, "verdict-incomplete")

        st.markdown(f"""
        <div class="doc-card">
            <strong>Verdict</strong>: <span class="{verdict_class}">{verdict}</span> &nbsp; [{colour}]
            <br><br>
            Matches: {len(matches)} &nbsp;|&nbsp; Partials: {len(partials)} &nbsp;|&nbsp;
            Mismatches: {len(mismatches)} &nbsp;|&nbsp; Missing: {len(missing)}
        </div>
        """, unsafe_allow_html=True)

        if mismatches or partials:
            with st.expander("⚠️ Flagged issues"):
                for r in mismatches:
                    st.error(f"**{r['field']}** mismatch: {r['pair'][0]} vs {r['pair'][1]}")
                for r in partials:
                    st.warning(f"**{r['field']}** partial match: {r['pair'][0]} vs {r['pair'][1]}")
    else:
        st.info("Upload at least two documents to see cross-verification results.")

    st.success("Done.")


if __name__ == "__main__":
    main()
