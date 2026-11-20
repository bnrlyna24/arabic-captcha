# Arabic Adversarial Text CAPTCHA

Generate Arabic text CAPTCHAs that humans can read but OCR/CNN models cannot.
Pipeline: Arabic word -> render (PIL) -> perturbation -> CAPTCHA image -> OCR attack + human test.

## Structure
- `fonts/`        Amiri, Scheherazade New, Cairo, Noto Naskh Arabic (run `setup_fonts.py`)
- `data/`         word list (`words.txt`, task 2) and generated images (git-ignored)
- `src/`          generator, perturbations, OCR code
- `notebooks/`    Colab notebooks
- `results/`      tables and plots
- `report/`       report drafts

## Setup (local)
```bash
pip install -r requirements.txt
python setup_fonts.py
# Tesseract + Arabic model (Linux/Colab):
sudo apt-get install -y tesseract-ocr tesseract-ocr-ara
```

## Setup (Colab)
```python
!git clone https://github.com/<your-user>/arabic-captcha.git
%cd arabic-captcha
!pip install -q -r requirements.txt
!apt-get install -y -q tesseract-ocr tesseract-ocr-ara
!python setup_fonts.py
```

## Team workflow
- A and B each work on their own branch (`a/generator`, `b/ocr`), then open a pull request into `main`.
- Never commit generated images or model weights.
- Pull before you start working each day.
