"""Download and verify the Arabic fonts required for CAPTCHA generation."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import paths  # noqa: E402
from generator import ensure_fonts  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Download/verify Arabic fonts for CAPTCHA generation.")
    parser.add_argument("--out", default=str(paths.FONTS_DIR), help="Target font directory")
    args = parser.parse_args()

    fonts = ensure_fonts(args.out)
    if not fonts:
        sys.exit("Failed to prepare any fonts.")
    print(f"Fonts ready ({len(fonts)}): {', '.join(sorted(fonts))}")
    for name, path in sorted(fonts.items()):
        print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
