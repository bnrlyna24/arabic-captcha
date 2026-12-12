# Arabic Adversarial Text CAPTCHA

An Arabic text CAPTCHA generator, adversarial perturbation pipeline, automated attacker suite (Tesseract OCR and CRNN), human readability survey analysis, and interactive Gradio studio.

## Project Folder Structure

```text
├── 01_REPORT/
│   └── figures/               # Report-ready plots & CAPTCHA sample grids
├── 02_DOCUMENTATION/
│   └── architecture_diagram.png
├── 03_CODE/
│   ├── README.md
│   ├── requirements.txt
│   ├── src/                   # All Python scripts (.py only)
│   │   ├── app.py             # Gradio web interface
│   │   ├── demo.py            # Launcher wrapper for app.py
│   │   ├── paths.py           # Centralized path resolution to 05_DATASETS/
│   │   ├── pipeline.py        # Shared generation & perturbation helpers
│   │   ├── generator.py       # Arabic CAPTCHA renderer (Pillow + Raqm / reshaper + bidi)
│   │   ├── perturbations.py   # Elastic distortion, Gaussian noise, and rotation attacks
│   │   ├── ocr.py             # Tesseract (`ara`) attacker and scorer
│   │   ├── crnn.py            # CRNN (CNN + BiLSTM + CTC) model & CRNNReader
│   │   ├── crnn_text.py       # Arabic text normalization & CTC encoding/decoding
│   │   ├── train_crnn.py      # CRNN training CLI
│   │   ├── evaluate.py        # Attacker evaluation CLI
│   │   ├── analyze_survey.py  # Post-survey analysis CLI
│   │   └── setup_fonts.py     # Download/verify Arabic fonts
│   ├── notebooks/             # Jupyter notebooks (.ipynb only)
│   │   └── genAI_project.ipynb
│   └── .git/
├── 04_DEFENSE/
├── 05_DATASETS/               # Datasets, word lists, fonts, models, and dataset_links.md
├── 06_PEER_EVALUATION/
└── 07_EXTRA/
    └── screenshots/
```

## Setup

1. **Install Python dependencies:**
   ```powershell
   pip install -r 03_CODE/requirements.txt
   ```
2. **Install Tesseract OCR with Arabic language data (`ara`):**
   - Windows: install Tesseract OCR (`C:\Program Files\Tesseract-OCR\tesseract.exe`, auto-detected by `03_CODE/src/ocr.py`) with the `ara` traineddata pack.
   - Linux / Colab: `apt-get install -y tesseract-ocr tesseract-ocr-ara`
3. **Verify Arabic fonts (`05_DATASETS/fonts/`):**
   ```powershell
   python 03_CODE/src/setup_fonts.py
   ```

## Launch the Interactive Interface

From the project root:
```powershell
python 03_CODE/src/app.py
```
*(Or using Anaconda Python on Windows: `C:\Users\THINKPAD\anaconda3\python.exe 03_CODE\src\app.py`, or `python 03_CODE/src/demo.py`.)*

Open **http://127.0.0.1:7860** in your browser. Tabs:
1. **Generator & Attacker Lab** — Generates clean and perturbed `200x70` Arabic CAPTCHAs live using `generator.py` and `perturbations.py`, then runs Tesseract (`ara`) and loaded CRNN models on both.
2. **Human CAPTCHA Challenge** — Interactive typing test backed by the live generator (or `05_DATASETS/clean/`) with score tracking and attacker comparison.
3. **Batch Dataset Generator** — Generates custom batches (4–200 images) with `labels.csv` and exports a downloadable `.zip`.
4. **Survey & Benchmark Results** — Displays the 23-participant survey tables and Security-vs-Readability trade-off plots.

## CLI Workflows

```powershell
# Generate 500 clean CAPTCHAs
python 03_CODE/src/generator.py

# Train CRNN attackers (clean-trained & attack-aware)
python 03_CODE/src/train_crnn.py --tag clean --perturb-prob 0.0 --epochs 20 --epoch-size 8000
python 03_CODE/src/train_crnn.py --tag attack --perturb-prob 0.8 --epochs 20 --epoch-size 8000

# Evaluate Tesseract OCR & CRNN checkpoints
python 03_CODE/src/evaluate.py

# Run human survey vs OCR trade-off analysis
python 03_CODE/src/analyze_survey.py
```
