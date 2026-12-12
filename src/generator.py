"""Arabic CAPTCHA generator (Project 11: Arabic Adversarial Text CAPTCHA).

Usage (from the project folder):
    python generator.py                       # 500 clean CAPTCHAs from words.txt
    python generator.py --n 100 --seed 7      # other size / seed
    python generator.py --rotate --noise 1.0  # add rotation and blur

Use in code:
    from generator import ensure_fonts, load_words, render_captcha
    fonts = ensure_fonts()
    img = render_captcha("مكتبة", fonts["Amiri"])
"""
import argparse
import csv
import random
import urllib.request
from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

IMG_W, IMG_H = 200, 70          # standard CAPTCHA size
FONT_MIN, FONT_MAX = 32, 40     # readable by humans
MIN_LEN, MAX_LEN = 3, 6         # word length in letters

GF = "https://github.com/google/fonts/raw/main/ofl/"
FONT_URLS = {
    "Amiri":        GF + "amiri/Amiri-Regular.ttf",
    "Scheherazade": GF + "scheherazadenew/ScheherazadeNew-Regular.ttf",
    "Cairo":        GF + "cairo/Cairo%5Bslnt%2Cwght%5D.ttf",
    "NotoNaskh":    GF + "notonaskharabic/NotoNaskhArabic%5Bwght%5D.ttf",
}

# Raqm (HarfBuzz) shapes Arabic correctly with every font. If it is missing,
# we fall back to arabic_reshaper + bidi (works only with fonts that have the
# Arabic presentation-form glyphs: Amiri and Noto Naskh).
USE_RAQM = features.check("raqm")
_reshaper = arabic_reshaper.ArabicReshaper()


# ----------------------------------------------------------------- fonts
def ensure_fonts(font_dir="fonts"):
    """Download the 4 fonts if needed. Returns {font name: file path}."""
    font_dir = Path(font_dir)
    font_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, url in FONT_URLS.items():
        path = font_dir / f"{name}.ttf"
        if not path.exists():
            try:
                urllib.request.urlretrieve(url, path)
            except Exception as e:
                print(f"FAILED to download {name}: {e}")
                continue
        paths[name] = str(path)
    return paths


def prepare_text(word):
    """Return (text_to_draw, extra_kwargs_for_PIL) with correct Arabic shaping."""
    if USE_RAQM:
        return word, dict(direction="rtl", language="ar")
    return get_display(_reshaper.reshape(word)), {}


def load_font(path, size, raw=False):
    use_raqm = USE_RAQM and not raw
    layout = ImageFont.Layout.RAQM if use_raqm else ImageFont.Layout.BASIC
    return ImageFont.truetype(path, size, layout_engine=layout)


def font_supports(path, words):
    """True if the font has every glyph needed (only matters without Raqm)."""
    from fontTools.ttLib import TTFont
    cmap = TTFont(path).getBestCmap()
    for w in words:
        text, _ = prepare_text(w)
        if any(ord(ch) not in cmap for ch in text if not ch.isspace()):
            return False
    return True


# ----------------------------------------------------------------- words
def load_words(path=None):
    """Read one word per line; keep 3-6 letter words, remove duplicates."""
    if path is None:
        try:
            import paths
            p = paths.DATA_DIR / "words.txt"
        except Exception:
            p = Path("data/words.txt")
    else:
        p = Path(path)
    if not p.exists() and Path("words.txt").exists():
        p = Path("words.txt")
    lines = p.read_text(encoding="utf-8").splitlines()
    words = [w.strip() for w in lines if w.strip()]
    return [w for w in dict.fromkeys(words) if MIN_LEN <= len(w) <= MAX_LEN]


# ------------------------------------------------------------- rendering
def render_captcha(word, font_path, noise=0.0, rotate=False, font_size=None):
    """Return a 200x70 RGB CAPTCHA image of an Arabic word.
    noise     : Gaussian blur radius (0 = off).
    rotate    : if True, rotate randomly between -30 and +30 degrees.
    font_size : optional fixed font size (clamped to [FONT_MIN, FONT_MAX] if it fits,
                otherwise shrunk to fit inside the image).
    """
    text, kw = prepare_text(word)
    probe = ImageDraw.Draw(Image.new("RGB", (IMG_W, IMG_H)))

    start_size = min(FONT_MAX, max(FONT_MIN, int(font_size))) if font_size is not None else FONT_MAX
    # biggest font size in [FONT_MIN, start_size] that fits inside the image with a margin
    for size in range(start_size, FONT_MIN - 1, -1):
        font = load_font(font_path, size)
        l, t, r, b = probe.textbbox((0, 0), text, font=font, **kw)
        if (r - l) <= IMG_W - 20 and (b - t) <= IMG_H - 10:
            break

    img = Image.new("RGB", (IMG_W, IMG_H), "white")
    draw = ImageDraw.Draw(img)
    l, t, r, b = draw.textbbox((0, 0), text, font=font, **kw)
    x = (IMG_W - (r - l)) // 2 - l
    y = (IMG_H - (b - t)) // 2 - t
    draw.text((x, y), text, font=font, fill="black", **kw)

    if rotate:
        img = img.rotate(random.randint(-30, 30), expand=1, fillcolor="white")
        img = img.resize((IMG_W, IMG_H))
    if noise > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=noise))
    return img


def generate_dataset(words, font_paths, n=500, out_dir="data/clean",
                     seed=42, noise=0.0, rotate=False):
    """Generate n CAPTCHAs, save PNGs in out_dir and labels in
    <out_dir>/../clean_labels.csv. Returns the list of label rows."""
    random.seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()

    if not USE_RAQM:  # drop fonts that miss glyphs
        font_paths = {k: v for k, v in font_paths.items() if font_supports(v, words)}
    names = list(font_paths)

    pool = words.copy()
    random.shuffle(pool)
    rows = []
    for i in range(n):
        word = pool[i % len(pool)]
        font_name = names[i % len(names)]
        img = render_captcha(word, font_paths[font_name], noise=noise, rotate=rotate)
        filename = f"img_{i:04d}.png"
        img.save(out_dir / filename)
        rows.append({"filename": filename, "word": word, "font": font_name})

    csv_path = out_dir.parent / "clean_labels.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "word", "font"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    try:
        import paths
        default_words = str(paths.DATA_DIR / "words.txt")
        default_fonts = str(paths.FONTS_DIR)
        default_out = str(paths.DATA_DIR / "clean")
    except Exception:
        default_words, default_fonts, default_out = "data/words.txt", "fonts", "data/clean"

    p = argparse.ArgumentParser(description="Generate Arabic CAPTCHA images")
    p.add_argument("--words", default=default_words)
    p.add_argument("--fonts", default=default_fonts)
    p.add_argument("--out", default=default_out)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--rotate", action="store_true")
    a = p.parse_args()

    words = load_words(a.words)
    fonts = ensure_fonts(a.fonts)
    rows = generate_dataset(words, fonts, a.n, a.out, a.seed, a.noise, a.rotate)
    print(f"Saved {len(rows)} images in {a.out} and labels in "
          f"{Path(a.out).parent / 'clean_labels.csv'}")


if __name__ == "__main__":
    main()
