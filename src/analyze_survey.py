"""Post-survey analysis: human accuracy & readability vs. attacker OCR & security trade-off."""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import paths  # noqa: E402

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_NON_ARABIC = re.compile(r"[^ء-ي]")


def normalize(text: str) -> str:
    """Normalize Arabic strings identically to ocr.normalize."""
    text = _DIACRITICS.sub("", str(text or ""))
    text = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )
    return _NON_ARABIC.sub("", text)


def load_ocr_baseline(ocr_table_csv=None, eval_summary_csv=None):
    """Load OCR rates from eval_summary.csv if available, else ocr_attacked_table.csv + notebook measurements."""
    rates = {
        "clean": 0.768,
        "distortion 1.0": 0.178,
        "rotation 0.6": 0.194,
        "noise 1.0": 0.242,
        "combo": 0.270,
    }
    by_font_rates = {
        ("combo", "Amiri"): 0.216,
        ("combo", "Cairo"): 0.192,
        ("combo", "NotoNaskh"): 0.280,
        ("combo", "Scheherazade"): 0.392,
    }

    ocr_table_path = Path(ocr_table_csv or paths.OCR_TABLE_CSV)
    if ocr_table_path.exists():
        tbl = pd.read_csv(ocr_table_path, encoding="utf-8")
        for _, row in tbl.iterrows():
            setting = str(row["setting"])
            rates[setting] = float(row["all fonts"])
            for col in tbl.columns:
                if col not in ("setting", "all fonts"):
                    by_font_rates[(setting, col)] = float(row[col])

    eval_path = Path(eval_summary_csv or (paths.DATA_DIR / "eval_summary.csv"))
    if eval_path.exists():
        edf = pd.read_csv(eval_path, encoding="utf-8")
        tess = edf[edf["attacker"] == "Tesseract (ara)"]
        for _, row in tess.iterrows():
            setting = str(row["setting"])
            rates[setting] = float(row["ocr_rate"])
            for col in tess.columns:
                if col not in ("setting", "attacker", "ocr_rate", "char_accuracy", "security_index", "n"):
                    by_font_rates[(setting, col)] = float(row[col])

    return rates, by_font_rates


def compute_survey_tables(
    key_csv=None,
    responses_csv=None,
    ocr_table_csv=None,
    eval_summary_csv=None,
):
    """Return (summary_by_setting_df, by_font_df, raw_responses_long_df)."""
    key_path = Path(key_csv or (paths.DATA_DIR / "survey_key.csv"))
    resp_path = Path(responses_csv or (paths.DATA_DIR / "survey_responses.csv"))

    key = pd.read_csv(key_path, encoding="utf-8")
    responses = pd.read_csv(resp_path, encoding="utf-8")

    rows = []
    for _, k in key.iterrows():
        tcol = next(c for c in responses.columns if c.startswith(f"{k.q}: Type"))
        rcol = next(c for c in responses.columns if c.startswith(f"{k.q}: How"))
        for resp_idx, (ans, rate) in enumerate(zip(responses[tcol], responses[rcol])):
            rows.append(
                {
                    "participant": resp_idx + 1,
                    "q": k.q,
                    "setting": k.setting,
                    "font": k.font,
                    "word": k.word,
                    "answer": "" if pd.isna(ans) else str(ans).strip(),
                    "correct": normalize(ans) == normalize(k.word),
                    "readability": float(rate),
                }
            )
    raw = pd.DataFrame(rows)

    ocr_rates, ocr_by_font = load_ocr_baseline(ocr_table_csv, eval_summary_csv)

    human = (
        raw.groupby("setting", as_index=False)
        .agg(
            human_success=("correct", "mean"),
            readability=("readability", "mean"),
            n=("correct", "size"),
        )
    )
    human["ocr_rate"] = human["setting"].map(ocr_rates)
    human["security"] = 1.0 - human["ocr_rate"]
    human["tradeoff"] = human["security"] * (human["readability"] / 5.0)
    human = human.sort_values("tradeoff", ascending=False).reset_index(drop=True)

    by_font = (
        raw.groupby(["setting", "font"], as_index=False)
        .agg(
            human_success=("correct", "mean"),
            readability=("readability", "mean"),
            n=("correct", "size"),
        )
    )
    by_font["ocr_rate"] = [
        ocr_by_font.get((s, f), ocr_rates.get(s))
        for s, f in zip(by_font["setting"], by_font["font"])
    ]
    by_font["security"] = 1.0 - by_font["ocr_rate"]
    by_font["tradeoff"] = by_font["security"] * (by_font["readability"] / 5.0)

    return human, by_font, raw


def main():
    parser = argparse.ArgumentParser(description="Analyze Arabic CAPTCHA human survey and OCR trade-off.")
    parser.add_argument("--key", default=str(paths.DATA_DIR / "survey_key.csv"))
    parser.add_argument("--responses", default=str(paths.DATA_DIR / "survey_responses.csv"))
    parser.add_argument("--ocr-table", default=str(paths.OCR_TABLE_CSV))
    parser.add_argument("--eval-summary", default=str(paths.DATA_DIR / "eval_summary.csv"))
    parser.add_argument("--out-summary", default=str(paths.DATA_DIR / "survey_summary.csv"))
    parser.add_argument("--out-font", default=str(paths.DATA_DIR / "survey_by_font.csv"))
    args = parser.parse_args()

    human, by_font, raw = compute_survey_tables(
        key_csv=args.key,
        responses_csv=args.responses,
        ocr_table_csv=args.ocr_table,
        eval_summary_csv=args.eval_summary,
    )

    Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
    human.round(4).to_csv(args.out_summary, index=False, encoding="utf-8")
    by_font.round(4).to_csv(args.out_font, index=False, encoding="utf-8")

    print(f"Survey participants: {raw['participant'].nunique()} | Total answers: {len(raw)}")
    print("\n=== Summary by Setting ===")
    print(human.round(3).to_string(index=False))
    print("\n=== Summary by Setting & Font ===")
    print(by_font.round(3).to_string(index=False))
    print(f"\nSaved: {args.out_summary} and {args.out_font}")


if __name__ == "__main__":
    main()
