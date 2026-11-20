"""Download the 4 Arabic fonts into ./fonts (run: python setup_fonts.py)."""
import os
import urllib.request
from urllib.parse import quote

BASE = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
FONTS = {
    "Amiri-Regular.ttf": "amiri/Amiri-Regular.ttf",
    "ScheherazadeNew-Regular.ttf": "scheherazadenew/ScheherazadeNew-Regular.ttf",
    "Cairo.ttf": "cairo/Cairo[slnt,wght].ttf",
    "NotoNaskhArabic.ttf": "notonaskharabic/NotoNaskhArabic[wght].ttf",
}

os.makedirs("fonts", exist_ok=True)
for name, path in FONTS.items():
    dest = os.path.join("fonts", name)
    if os.path.exists(dest) and os.path.getsize(dest) > 10_000:
        print("already there:", name)
        continue
    url = BASE + quote(path, safe="/")
    try:
        urllib.request.urlretrieve(url, dest)
        print("downloaded:", name, os.path.getsize(dest), "bytes")
    except Exception as e:
        print("FAILED:", name, e)
