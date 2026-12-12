"""Centralized path resolution for the restructured project layout."""
import sys
from pathlib import Path

# Keep 03_CODE/src strictly .py-only without __pycache__ clutter
sys.dont_write_bytecode = True

SRC_DIR = Path(__file__).resolve().parent
CODE_DIR = SRC_DIR.parent
PROJECT_ROOT = CODE_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DATASETS_ROOT = PROJECT_ROOT / "05_DATASETS" if (PROJECT_ROOT / "05_DATASETS").is_dir() else PROJECT_ROOT

CLEAN_DIR = DATASETS_ROOT / "clean"
CLEAN_LABELS = DATASETS_ROOT / "clean_labels.csv"
DATA_DIR = DATASETS_ROOT / "data"
FONTS_DIR = DATASETS_ROOT / "fonts"
MODELS_DIR = DATASETS_ROOT / "models"
OCR_TABLE_CSV = DATASETS_ROOT / "ocr_attacked_table.csv"

REPORT_FIGURES_DIR = PROJECT_ROOT / "01_REPORT" / "figures"
DOCS_DIR = PROJECT_ROOT / "02_DOCUMENTATION"
EXTRA_SCREENSHOTS_DIR = PROJECT_ROOT / "07_EXTRA" / "screenshots"
