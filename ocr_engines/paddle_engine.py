"""
PaddleOCR wrapper with confidence filter.
Primary engine for Aadhaar/PAN/Voter ID OCR.
"""


def run_paddleocr(image_path_or_array, min_confidence=0.3, log_callback=None):
    """
    Run PaddleOCR on image (file path or BGR numpy array).
    Returns (text: str, available: bool).
    """
    def info(msg):
        if log_callback:
            log_callback(msg)

    try:
        from paddleocr import PaddleOCR
    except ImportError:
        return "", False

    try:
        info("Initializing PaddleOCR (first run downloads models ~50MB)...")
        ocr = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            show_log=False,
            use_gpu=False,
        )

        result = ocr.ocr(image_path_or_array, cls=True)

        if not result or result == [None]:
            return "", True

        lines = []
        for page in result:
            if not page:
                continue
            for item in page:
                if not item or len(item) < 2:
                    continue
                text_info = item[1]
                if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                    text = str(text_info[0]).strip()
                    confidence = float(text_info[1])
                    if text and confidence > min_confidence:
                        lines.append(text)

        combined = "\n".join(lines)
        return combined, True

    except Exception as e:
        if log_callback:
            log_callback(f"PaddleOCR failed: {e}")
        return "", False
