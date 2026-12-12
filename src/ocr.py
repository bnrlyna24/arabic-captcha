"""Task 4: OCR scorer. Tesseract (lang='ara') as the attacker + ocr_rate().

ocr_rate = fraction of images whose OCR output exactly equals the true word
(after light normalisation). Security index = 1 - ocr_rate.
"""
import os
import platform
import re
import shutil

import pytesseract
from PIL import Image


def configure_tesseract():
    """Locate the Tesseract binary automatically on Windows if not on PATH."""
    if shutil.which("tesseract"):
        return pytesseract.pytesseract.tesseract_cmd
    if platform.system() == "Windows":
        candidates = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
        ]
        for path in candidates:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                return path
    return pytesseract.pytesseract.tesseract_cmd


configure_tesseract()


_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # tashkeel + tatweel
_NON_ARABIC = re.compile(r"[^ء-ي]")  # keep base Arabic letters only


def normalize(text: str) -> str:
    """Make OCR output and ground truth comparable."""
    text = _DIACRITICS.sub("", text or "")
    text = (text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
                .replace("ى", "ي").replace("ة", "ه"))
    return _NON_ARABIC.sub("", text)


# Attempts, in order: (psm, border). Tesseract is inconsistent: some images are read
# only with psm 7, others only with psm 8, and a border helps or hurts case by case.
# We keep the first attempt that returns any Arabic letters.
ATTEMPTS = [(7, 10), (8, 10), (7, 0), (8, 0), (6, 0)]


def _read(img: Image.Image, psm: int, pad: int) -> str:
    img = img.convert("L")
    if pad:
        canvas = Image.new("L", (img.width + 2 * pad, img.height + 2 * pad), 255)
        canvas.paste(img, (pad, pad))
        img = canvas
    return pytesseract.image_to_string(img, lang="ara", config=f"--psm {psm} --oem 1").strip()


def ocr_predict(img: Image.Image, attempts=ATTEMPTS) -> str:
    """Run Tesseract on one PIL image and return the raw text.

    Tries several page-segmentation modes and returns the first non-empty
    Arabic result (a stronger, fairer attacker than a single fixed setting).
    """
    text = ""
    for psm, pad in attempts:
        text = _read(img, psm, pad)
        if normalize(text):
            return text
    return text


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ocr_rate(images, labels, verbose=False):
    """Return dict: word-level rate (exact match) and character accuracy, in 0-1.

    images: list of PIL images; labels: list of true words (same order).
    """
    hits, char_err, char_total, preds = 0, 0, 0, []
    for img, truth in zip(images, labels):
        pred = ocr_predict(img)
        preds.append(pred)
        p, t = normalize(pred), normalize(truth)
        hits += p == t
        char_err += _edit_distance(p, t)
        char_total += max(len(t), 1)
    n = max(len(labels), 1)
    out = {
        "ocr_rate": hits / n,                           # main metric (0-1)
        "char_accuracy": max(0.0, 1 - char_err / char_total),
        "security_index": 1 - hits / n,                 # 1 - OCR rate
        "n": len(labels),
        "predictions": preds,
    }
    if verbose:
        print(f"OCR rate {out['ocr_rate']:.1%} | char acc {out['char_accuracy']:.1%} | n={n}")
    return out


def score_folder(folder, csv_path, limit=None):
    """Score a folder of images + labels csv (columns: filename, word). Returns (result, dataframe)."""
    import os
    import pandas as pd
    df = pd.read_csv(csv_path, encoding="utf-8")
    if limit:
        df = df.head(limit)
    imgs = [Image.open(os.path.join(folder, f)) for f in df.filename]
    res = ocr_rate(imgs, df.word.tolist(), verbose=True)
    df = df.assign(prediction=res["predictions"])
    df["correct"] = [normalize(p) == normalize(t) for p, t in zip(df.prediction, df.word)]
    return res, df