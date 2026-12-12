"""Evaluate Tesseract OCR and CRNN attackers across clean and attacked Arabic CAPTCHA settings."""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import paths  # noqa: E402
from pipeline import PRESET_RECIPES, apply_attack  # noqa: E402

EVAL_SETTINGS = {
    "clean": PRESET_RECIPES["Clean (no attack)"],
    "distortion 1.0": PRESET_RECIPES["Distortion 1.0"],
    "rotation 0.6": PRESET_RECIPES["Rotation 0.6"],
    "noise 1.0": PRESET_RECIPES["Noise 1.0"],
    "combo": PRESET_RECIPES["Combo: rotation 0.4 + distortion 0.6"],
}


def load_base_dataset(clean_dir, labels_csv, limit=None):
    df = pd.read_csv(labels_csv, encoding="utf-8")
    if limit:
        df = df.head(limit).copy()
    imgs = [Image.open(Path(clean_dir) / fname).convert("RGB") for fname in df["filename"]]
    return df, imgs


def prepare_images_for_setting(setting_name, recipe, base_df, base_imgs, attacked_root, materialize=False):
    """Load pre-generated attacked images if present, otherwise generate from clean images."""
    folder_map = {
        "distortion 1.0": Path(attacked_root) / "distortion_1.0",
        "rotation 0.6": Path(attacked_root) / "rotation_0.6",
        "noise 1.0": Path(attacked_root) / "noise_1.0",
        "combo": Path(attacked_root) / "combo_0.4_0.6",
    }
    if setting_name == "clean":
        return base_imgs

    folder = folder_map.get(setting_name)
    if folder and (folder / "labels.csv").exists():
        # Match row order to base_df so limit works consistently
        imgs = [Image.open(folder / fname).convert("RGB") for fname in base_df["filename"]]
        return imgs

    imgs = [apply_attack(img, recipe, seed=i) for i, img in enumerate(base_imgs)]
    if materialize and folder:
        folder.mkdir(parents=True, exist_ok=True)
        for fname, im in zip(base_df["filename"], imgs):
            im.save(folder / fname)
        base_df[["filename", "word", "font"]].to_csv(folder / "labels.csv", index=False, encoding="utf-8")
    return imgs


def score_with_tesseract(imgs, df):
    import ocr

    res = ocr.ocr_rate(imgs, df["word"].tolist(), verbose=False)
    correct = [ocr.normalize(p) == ocr.normalize(t) for p, t in zip(res["predictions"], df["word"])]
    scored = df.assign(prediction=res["predictions"], correct=correct)
    per_font = scored.groupby("font")["correct"].mean().to_dict()
    return {
        "attacker": "Tesseract (ara)",
        "ocr_rate": res["ocr_rate"],
        "char_accuracy": res["char_accuracy"],
        "security_index": res["security_index"],
        "n": res["n"],
        "per_font": per_font,
    }


def score_with_crnn(imgs, df, ckpt_path, attacker_name):
    import crnn
    import crnn_text as T

    reader = crnn.CRNNReader(str(ckpt_path))
    preds = reader.predict(imgs)
    gold = [T.normalize(w) for w in df["word"].tolist()]
    correct = [p == g for p, g in zip(preds, gold)]
    char_acc = float(
        sum(max(0.0, 1.0 - T.edit_distance(p, g) / max(len(g), 1)) for p, g in zip(preds, gold))
        / max(len(gold), 1)
    )
    ocr_rate = float(sum(correct) / max(len(correct), 1))
    scored = df.assign(prediction=preds, correct=correct)
    per_font = scored.groupby("font")["correct"].mean().to_dict()
    return {
        "attacker": attacker_name,
        "ocr_rate": ocr_rate,
        "char_accuracy": char_acc,
        "security_index": 1.0 - ocr_rate,
        "n": len(gold),
        "per_font": per_font,
    }


def run_evaluation(
    clean_dir=None,
    labels_csv=None,
    attacked_root=None,
    checkpoints=None,
    use_tesseract=True,
    limit=None,
    materialize=False,
    out_csv=None,
    out_font_csv=None,
):
    clean_dir = Path(clean_dir or paths.CLEAN_DIR)
    labels_csv = Path(labels_csv or paths.CLEAN_LABELS)
    attacked_root = Path(attacked_root or (paths.DATA_DIR / "attacked"))

    df, base_imgs = load_base_dataset(clean_dir, labels_csv, limit=limit)
    fonts = sorted(df["font"].unique())

    if checkpoints is None:
        checkpoints = []
        for tag, fname in [("CRNN (clean-trained)", "crnn_clean.pt"), ("CRNN (attack-trained)", "crnn_attack.pt")]:
            p = paths.MODELS_DIR / fname
            if p.exists():
                checkpoints.append((tag, p))

    summary_rows = []
    font_rows = []

    for setting_name, recipe in EVAL_SETTINGS.items():
        imgs = prepare_images_for_setting(
            setting_name, recipe, df, base_imgs, attacked_root, materialize=materialize
        )

        scorers = []
        if use_tesseract:
            scorers.append(("tesseract", None))
        for tag, ckpt in checkpoints:
            scorers.append((tag, ckpt))

        for kind, ckpt in scorers:
            if kind == "tesseract":
                metrics = score_with_tesseract(imgs, df)
            else:
                metrics = score_with_crnn(imgs, df, ckpt, kind)

            row = {
                "setting": setting_name,
                "attacker": metrics["attacker"],
                "ocr_rate": round(metrics["ocr_rate"], 4),
                "char_accuracy": round(metrics["char_accuracy"], 4),
                "security_index": round(metrics["security_index"], 4),
                "n": metrics["n"],
            }
            for f in fonts:
                val = round(metrics["per_font"].get(f, 0.0), 4)
                row[f] = val
                font_rows.append(
                    {
                        "setting": setting_name,
                        "attacker": metrics["attacker"],
                        "font": f,
                        "ocr_rate": val,
                        "security_index": round(1.0 - val, 4),
                    }
                )
            summary_rows.append(row)
            print(
                f"[{setting_name:14s}] {metrics['attacker']:22s} | "
                f"OCR: {metrics['ocr_rate']:.1%} | Char: {metrics['char_accuracy']:.1%} | "
                f"Security: {metrics['security_index']:.1%}"
            )

    summary_df = pd.DataFrame(summary_rows)
    font_df = pd.DataFrame(font_rows)

    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(out_csv, index=False, encoding="utf-8")
    if out_font_csv:
        Path(out_font_csv).parent.mkdir(parents=True, exist_ok=True)
        font_df.to_csv(out_font_csv, index=False, encoding="utf-8")
    return summary_df, font_df


def main():
    parser = argparse.ArgumentParser(description="Evaluate OCR and CRNN attackers on Arabic CAPTCHAs.")
    parser.add_argument("--clean-dir", default=str(paths.CLEAN_DIR))
    parser.add_argument("--labels", default=str(paths.CLEAN_LABELS))
    parser.add_argument("--attacked-dir", default=str(paths.DATA_DIR / "attacked"))
    parser.add_argument("--no-tesseract", action="store_true", help="Skip Tesseract OCR scoring")
    parser.add_argument("--no-crnn", action="store_true", help="Skip CRNN scoring")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N images")
    parser.add_argument("--materialize-combo", action="store_true", help="Save combo images under data/attacked/")
    parser.add_argument("--out", default=str(paths.DATA_DIR / "eval_summary.csv"))
    parser.add_argument("--out-font", default=str(paths.DATA_DIR / "eval_by_font.csv"))
    args = parser.parse_args()

    ckpts = [] if args.no_crnn else None
    run_evaluation(
        clean_dir=args.clean_dir,
        labels_csv=args.labels,
        attacked_root=args.attacked_dir,
        checkpoints=ckpts,
        use_tesseract=not args.no_tesseract,
        limit=args.limit,
        materialize=args.materialize_combo,
        out_csv=args.out,
        out_font_csv=args.out_font,
    )


if __name__ == "__main__":
    main()
