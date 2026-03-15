# ID OCR Project

Indian ID document OCR and cross-verification: Aadhaar, PAN, and Voter ID.

## Features

- **Aadhaar Card OCR** — Name, DOB, Gender, Aadhaar number
- **PAN Card OCR** — PAN number, Name, Father's name, DOB
- **Voter ID OCR** — Voter ID number, Name, DOB, Gender, Address
- **Multi-document verifier** — Cross-check name/DOB across documents
- **Preprocessing** — Blur detection, super resolution (Real-ESRGAN), color removal, binarization
- **Multi-engine OCR** — PaddleOCR, Tesseract (5-pass), TrOCR (blurry images)
- **Post-OCR correction** — Regex rules, cross-pass voting, optional LLM (Groq/OpenAI/local flan-t5)

## Setup

### 1. Clone / create project

```bash
cd id_ocr_project
```

### 2. Create virtual environment (recommended)

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Tesseract (required)

- **Windows:** Install from [UB-Mannheim tesseract](https://github.com/UB-Mannheim/tesseract/wiki), add to PATH.
- **Ubuntu/Debian:** `sudo apt install tesseract-ocr tesseract-ocr-hin`
- **Mac:** `brew install tesseract`

### 5. Environment variables (optional)

Copy `.env.example` to `.env` and fill in API keys if you use LLM correction:

```bash
cp .env.example .env
# Edit .env: GROQ_API_KEY=..., OPENAI_API_KEY=...
```

### 6. Real-ESRGAN weights (optional, for super resolution)

Download once and place in `models/`:

- [RealESRGAN_x2plus.pth](https://github.com/xinntao/Real-ESRGAN/releases) (~67MB)

## How to run

### Streamlit UI (recommended)

Upload documents in the browser and see extracted fields + cross-verification results:

```bash
cd id_ocr_project
pip install -r requirements.txt   # includes streamlit
streamlit run app.py
```

Then open the URL shown (e.g. http://localhost:8501). Upload one or more of: Aadhaar, PAN, Voter ID. Click **Run OCR & verification** to process and view results.

### Single entry point (all tasks)

```bash
python run.py --help
python run.py aadhaar --image path/to/aadhaar.jpg
python run.py pan --image path/to/pan.jpg
python run.py verify --aadhaar a.jpg --pan p.jpg --voter v.jpg
```

### Run modules directly

```bash
# Aadhaar OCR
python -m id_ocr_project.core.aadhaar_ocr --image uploads/aadhaar_sample.jpg

# PAN OCR
python -m id_ocr_project.core.pan_ocr --image uploads/pan_sample.jpg

# Multi-document verifier
python -m id_ocr_project.core.multi_doc_verifier --aadhaar a.jpg --pan p.jpg
```

### Save preprocessing stages (debug)

```bash
python run.py aadhaar --image aadhaar.jpg --save-stages
# Outputs in outputs/stages/
```

## Project layout

```
id_ocr_project/
├── core/                 # OCR pipelines (Aadhaar, PAN, Verifier, Fake detector)
├── preprocessing/        # Image pipeline (blur, super-res, color, binarize)
├── ocr_engines/          # PaddleOCR, Tesseract, TrOCR, voting
├── correction/           # LLM corrector, regex rules, name confidence
├── models/               # Real-ESRGAN weights (not in git)
├── uploads/              # Input images (not in git)
├── outputs/              # Stages, reports (not in git)
├── tests/                # Unit tests
├── notebooks/            # Demo notebooks
├── run.py                # Entry point
├── requirements.txt
├── .env.example
└── README.md
```

## License

Use according to your project terms.
