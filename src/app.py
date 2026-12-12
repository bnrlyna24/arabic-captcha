"""Gradio web interface for Arabic Adversarial Text CAPTCHA.

Directly uses the project's Arabic CAPTCHA generation model (src/generator.py)
and adversarial perturbation pipeline (src/perturbations.py), alongside the
Tesseract OCR and CRNN attackers and human survey benchmarks.

Run:
    python app.py
"""
import csv
import os
import random
import shutil
import sys
from pathlib import Path

import gradio as gr
import matplotlib
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import paths  # noqa: E402
from analyze_survey import compute_survey_tables  # noqa: E402
import crnn_text as T  # noqa: E402
from pipeline import (  # noqa: E402
    DEFAULT_PRESET,
    PRESET_RECIPES,
    apply_attack,
    build_recipe,
    format_recipe,
    generate_captcha_pair,
    get_available_fonts,
    get_word_pool,
)

# Optional attacker backends
try:
    import ocr as ocr_mod
    TESSERACT_AVAILABLE = True
    try:
        _langs = ocr_mod.pytesseract.get_languages()
        TESSERACT_ARA_OK = "ara" in _langs
    except Exception:
        TESSERACT_ARA_OK = False
except Exception:
    ocr_mod = None
    TESSERACT_AVAILABLE = False
    TESSERACT_ARA_OK = False

try:
    import torch
    import crnn as crnn_mod
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    crnn_mod = None
    TORCH_AVAILABLE = False

FONTS = get_available_fonts()
TEST_WORDS = get_word_pool(paths.DATA_DIR / "words.txt")
TRAIN_WORDS_PATH = paths.DATA_DIR / "train_words.txt"
TRAIN_WORDS = get_word_pool(TRAIN_WORDS_PATH) if TRAIN_WORDS_PATH.exists() else []
CLEAN_LABELS_PATH = paths.CLEAN_LABELS
CLEAN_DF = pd.read_csv(CLEAN_LABELS_PATH, encoding="utf-8") if CLEAN_LABELS_PATH.exists() else None


def load_crnn_readers():
    """Load any available CRNN checkpoints from 05_DATASETS/models/."""
    readers = {}
    if not TORCH_AVAILABLE:
        return readers
    models_dir = paths.MODELS_DIR
    if not models_dir.is_dir():
        return readers
    for ckpt in sorted(models_dir.glob("*.pt")):
        try:
            meta = torch.load(ckpt, map_location="cpu")
            cfg = meta.get("config", {}) if isinstance(meta, dict) else {}
            readers[ckpt.stem] = {
                "reader": crnn_mod.CRNNReader(str(ckpt)),
                "val_score": cfg.get("val_score"),
                "epochs": cfg.get("epochs"),
            }
        except Exception as exc:
            readers[ckpt.stem] = {"error": str(exc)}
    return readers


CRNN_READERS = load_crnn_readers()


def _status_banner():
    font_list = ", ".join(sorted(FONTS)) if FONTS else "None"
    tess_str = "Ready (`ara`)" if TESSERACT_ARA_OK else ("Installed (missing `ara`)" if TESSERACT_AVAILABLE else "Not detected")
    crnn_parts = []
    for name, info in CRNN_READERS.items():
        if "error" in info:
            crnn_parts.append(f"{name} (load error)")
        else:
            vs = info.get("val_score")
            note = f"val {vs:.0%}" if isinstance(vs, (int, float)) else "loaded"
            crnn_parts.append(f"`{name}` ({note})")
    crnn_str = ", ".join(crnn_parts) if crnn_parts else "No `.pt` checkpoints in `models/`"
    return (
        f"# Arabic Adversarial Text CAPTCHA — Studio\n"
        f"**Generator Fonts ({len(FONTS)}):** {font_list} &nbsp;|&nbsp; "
        f"**Test Words:** {len(TEST_WORDS)} &nbsp;|&nbsp; "
        f"**Tesseract OCR:** {tess_str} &nbsp;|&nbsp; "
        f"**CRNN Models:** {crnn_str}"
    )


def _normalize_for_match(text):
    if ocr_mod is not None:
        return ocr_mod.normalize(text or "")
    return T.normalize(text or "")


def evaluate_single_image(img, truth, label):
    """Run all available attackers on one PIL image and return table rows."""
    rows = []
    norm_truth = _normalize_for_match(truth)

    if TESSERACT_AVAILABLE and TESSERACT_ARA_OK:
        try:
            pred = ocr_mod.ocr_predict(img)
            ok = _normalize_for_match(pred) == norm_truth and norm_truth != ""
            rows.append([label, "Tesseract (ara)", pred or "—", "✅ Defeated" if not ok else "❌ Broken"])
        except Exception as exc:
            rows.append([label, "Tesseract (ara)", f"Error: {exc}", "⚠️ Unavailable"])
    else:
        rows.append([label, "Tesseract (ara)", "Tesseract/ara not available", "⚠️ Unavailable"])

    for name, info in CRNN_READERS.items():
        if "reader" not in info:
            rows.append([label, f"CRNN ({name})", info.get("error", "Load error"), "⚠️ Error"])
            continue
        pred = info["reader"].predict([img])[0]
        ok = T.normalize(pred) == T.normalize(truth) and T.normalize(truth) != ""
        vs = info.get("val_score")
        tag = f"CRNN ({name})" + (" [untrained]" if vs == 0.0 else "")
        rows.append([label, tag, pred or "—", "✅ Defeated" if not ok else "❌ Broken"])

    return rows


# ------------------------------------------------------------------ Tab 1: Generator Lab
def on_preset_change(preset_name):
    if preset_name == "Custom":
        return gr.update(), gr.update(), gr.update()
    recipe = PRESET_RECIPES.get(preset_name, [])
    vals = {"rotation": 0.0, "distortion": 0.0, "noise": 0.0}
    for k, s in recipe:
        vals[k] = float(s)
    return vals["rotation"], vals["distortion"], vals["noise"]


def pick_random_word(pool):
    if not pool:
        return "مكتبة"
    return random.choice(pool)


def generate_and_attack(
    word,
    font_choice,
    auto_fit,
    font_size,
    preset_name,
    rot_strength,
    dist_strength,
    noise_strength,
    seed_val,
    run_attackers,
):
    word = (word or "").strip()
    if not word:
        word = pick_random_word(TEST_WORDS)

    font_name = None if font_choice == "Random" else font_choice
    eff_size = None if auto_fit else int(font_size)
    eff_seed = random.randrange(10**6) if seed_val is None or int(seed_val) < 0 else int(seed_val)

    if preset_name != "Custom" and preset_name in PRESET_RECIPES:
        recipe = PRESET_RECIPES[preset_name]
    else:
        recipe = build_recipe(distortion=dist_strength, rotation=rot_strength, noise=noise_strength)

    clean_img, attacked_img, info = generate_captcha_pair(
        word=word,
        font_name=font_name,
        font_size=eff_size,
        recipe=recipe,
        seed=eff_seed,
        fonts=FONTS,
    )

    info_md = (
        f"**Word:** `{info['word']}` &nbsp;|&nbsp; "
        f"**Font:** `{info['font']}` &nbsp;|&nbsp; "
        f"**Size:** `{info['font_size']}` &nbsp;|&nbsp; "
        f"**Recipe:** `{info['recipe']}` &nbsp;|&nbsp; "
        f"**Seed:** `{info['seed']}`"
    )

    if run_attackers:
        rows = evaluate_single_image(clean_img, info["word"], "Clean")
        rows += evaluate_single_image(attacked_img, info["word"], "Attacked")
        attack_df = pd.DataFrame(rows, columns=["Image", "Attacker", "Prediction", "Status"])
    else:
        attack_df = pd.DataFrame(
            [["—", "Run Attackers disabled", "Click 'Generate & Evaluate' with attacker check enabled", "—"]],
            columns=["Image", "Attacker", "Prediction", "Status"],
        )

    return word, clean_img, attacked_img, info_md, attack_df


# ------------------------------------------------------------------ Tab 2: Human Challenge
def _score_text(correct, total):
    if total == 0:
        return "Score: 0 / 0"
    return f"Score: {correct} / {total} ({correct / total:.0%})"


def new_challenge(source_mode, font_choice, preset_name, state):
    recipe = PRESET_RECIPES.get(preset_name, [])
    seed = random.randrange(10**6)

    if source_mode == "Saved Clean Dataset" and CLEAN_DF is not None and paths.CLEAN_DIR.is_dir():
        pool = CLEAN_DF if font_choice == "Random" else CLEAN_DF[CLEAN_DF["font"] == font_choice]
        if len(pool) == 0:
            pool = CLEAN_DF
        row = pool.iloc[random.randrange(len(pool))]
        clean_img = Image.open(paths.CLEAN_DIR / row["filename"]).convert("RGB")
        attacked_img = apply_attack(clean_img, recipe, seed=seed)
        word = row["word"]
        used_font = row["font"]
    else:
        word = pick_random_word(TEST_WORDS)
        font_name = None if font_choice == "Random" else font_choice
        _, attacked_img, info = generate_captcha_pair(
            word=word, font_name=font_name, recipe=recipe, seed=seed, fonts=FONTS
        )
        used_font = info["font"]

    new_state = dict(state, word=word, font=used_font, recipe=format_recipe(recipe), answered=False, img=attacked_img)
    meta = f"Font: **{used_font}** | Attack: **{new_state['recipe']}**"
    return attacked_img, "", "", meta, new_state


def check_challenge(answer, state):
    if not state.get("word") or state.get("answered"):
        return "Press **New CAPTCHA** first.", _score_text(state["correct"], state["total"]), pd.DataFrame(), state

    ok = _normalize_for_match(answer) == _normalize_for_match(state["word"]) and _normalize_for_match(answer) != ""
    new_state = dict(
        state,
        answered=True,
        total=state["total"] + 1,
        correct=state["correct"] + int(ok),
    )
    msg = (
        f"✅ **Correct!** (`{state['word']}`)"
        if ok
        else f"❌ **Incorrect.** The true word was: **`{state['word']}`**"
    )
    rows = evaluate_single_image(state["img"], state["word"], "Challenge")
    df = pd.DataFrame(rows, columns=["Image", "Attacker", "Prediction", "Status"])
    return msg, _score_text(new_state["correct"], new_state["total"]), df, new_state


def reset_challenge(source_mode, font_choice, preset_name, state):
    base_state = {"word": None, "font": None, "recipe": None, "answered": False, "correct": 0, "total": 0, "img": None}
    img, ans, msg, meta, st = new_challenge(source_mode, font_choice, preset_name, base_state)
    return img, ans, msg, _score_text(0, 0), meta, pd.DataFrame(), st


# ------------------------------------------------------------------ Tab 3: Batch Generator
def run_batch_generation(n_images, font_choice, preset_name, rot_s, dist_s, noise_s, seed_val):
    n_images = max(1, min(200, int(n_images)))
    eff_seed = random.randrange(10**6) if seed_val is None or int(seed_val) < 0 else int(seed_val)
    rng = random.Random(eff_seed)

    if preset_name != "Custom" and preset_name in PRESET_RECIPES:
        recipe = PRESET_RECIPES[preset_name]
    else:
        recipe = build_recipe(distortion=dist_s, rotation=rot_s, noise=noise_s)

    out_dir = paths.DATA_DIR / "generated_batch"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = TEST_WORDS.copy()
    rng.shuffle(pool)
    font_names = [font_choice] if font_choice in FONTS else sorted(FONTS)

    rows = []
    gallery = []
    for i in range(n_images):
        word = pool[i % len(pool)]
        fname_font = font_names[i % len(font_names)]
        _, attacked_img, info = generate_captcha_pair(
            word=word,
            font_name=fname_font,
            recipe=recipe,
            seed=eff_seed + i,
            fonts=FONTS,
        )
        fname = f"gen_{i:04d}.png"
        attacked_img.save(out_dir / fname)
        rows.append({"filename": fname, "word": word, "font": info["font"], "recipe": info["recipe"]})
        if len(gallery) < 16:
            gallery.append((attacked_img, f"{word} ({info['font']})"))

    csv_path = out_dir / "labels.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "word", "font", "recipe"])
        writer.writeheader()
        writer.writerows(rows)

    zip_base = paths.DATA_DIR / "generated_batch"
    zip_path = shutil.make_archive(str(zip_base), "zip", str(out_dir))
    summary = (
        f"Generated **{len(rows)}** CAPTCHAs using `{format_recipe(recipe)}` "
        f"(seed `{eff_seed}`). Saved to `data/generated_batch/`."
    )
    return gallery, summary, zip_path


# ------------------------------------------------------------------ Tab 4: Survey & Benchmark Dashboard
def make_survey_plots(summary_df, by_font_df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left: Human success vs OCR rate grouped bar chart
    settings = summary_df["setting"].tolist()
    x = range(len(settings))
    w = 0.36
    ax1.bar([i - w / 2 for i in x], summary_df["human_success"] * 100, width=w, label="Human Success (%)", color="#2563eb")
    ax1.bar([i + w / 2 for i in x], summary_df["ocr_rate"] * 100, width=w, label="Tesseract OCR (%)", color="#dc2626")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(settings, rotation=15, ha="right")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Human Success vs. Tesseract OCR Rate")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.25)

    # Right: Security vs Readability trade-off scatter
    for _, r in summary_df.iterrows():
        ax2.scatter(r["readability"], r["security"] * 100, s=140, zorder=3)
        ax2.annotate(
            f"{r['setting']}\n(trade-off {r['tradeoff']:.2f})",
            (r["readability"], r["security"] * 100),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )
    ax2.set_xlabel("Human Readability (1–5)")
    ax2.set_ylabel("Security Index = 1 - OCR Rate (%)")
    ax2.set_xlim(2.5, 5.1)
    ax2.set_ylim(0, 100)
    ax2.set_title("Security vs. Readability Trade-off")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def refresh_survey_dashboard():
    if not (paths.DATA_DIR / "survey_key.csv").exists() or not (paths.DATA_DIR / "survey_responses.csv").exists():
        empty = pd.DataFrame([{"info": "survey_key.csv or survey_responses.csv not found"}])
        return empty, empty, None
    summary_df, by_font_df, _ = compute_survey_tables()
    fig = make_survey_plots(summary_df, by_font_df)
    return summary_df.round(3), by_font_df.round(3), fig


def build_interface():
    font_choices = ["Random"] + sorted(FONTS)
    preset_choices = list(PRESET_RECIPES.keys()) + ["Custom"]

    with gr.Blocks(title="Arabic Adversarial CAPTCHA Studio") as app:
        gr.Markdown(_status_banner())

        with gr.Tabs():
            # ---------------- TAB 1 ----------------
            with gr.Tab("1. Generator & Attacker Lab"):
                with gr.Row():
                    with gr.Column(scale=1):
                        word_in = gr.Textbox(
                            label="Arabic Word (3–6 letters)",
                            value="مكتبة",
                            rtl=True,
                            placeholder="اكتب كلمة عربية",
                        )
                        with gr.Row():
                            rand_test_btn = gr.Button("Random Test Word")
                            rand_train_btn = gr.Button("Random Train Word")

                        font_in = gr.Dropdown(font_choices, value="Random", label="Arabic Font")
                        with gr.Row():
                            autofit_in = gr.Checkbox(value=True, label="Auto-fit Font Size (32–40)")
                            size_in = gr.Slider(32, 40, value=36, step=1, label="Font Size (when manual)")

                        preset_in = gr.Dropdown(preset_choices, value=DEFAULT_PRESET, label="Perturbation Preset")
                        rot_in = gr.Slider(0.0, 1.0, value=0.4, step=0.05, label="Rotation Strength (0..1 -> ±30°)")
                        dist_in = gr.Slider(0.0, 1.0, value=0.6, step=0.05, label="Elastic Distortion Strength (0..1)")
                        noise_in = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Gaussian Noise Strength (0..1)")

                        with gr.Row():
                            seed_in = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
                            run_att_in = gr.Checkbox(value=True, label="Evaluate with OCR & CRNN")

                        gen_btn = gr.Button("Generate & Evaluate CAPTCHA", variant="primary")

                    with gr.Column(scale=1):
                        with gr.Row():
                            clean_out = gr.Image(type="pil", label="Clean CAPTCHA (Generator Output)", height=160, interactive=False)
                            att_out = gr.Image(type="pil", label="Adversarial CAPTCHA (Perturbed)", height=160, interactive=False)
                        info_out = gr.Markdown()
                        att_table_out = gr.Dataframe(
                            headers=["Image", "Attacker", "Prediction", "Status"],
                            interactive=False,
                            label="Attacker Results",
                        )

                preset_in.change(on_preset_change, [preset_in], [rot_in, dist_in, noise_in])
                rand_test_btn.click(lambda: pick_random_word(TEST_WORDS), None, [word_in])
                rand_train_btn.click(lambda: pick_random_word(TRAIN_WORDS or TEST_WORDS), None, [word_in])

                gen_inputs = [
                    word_in, font_in, autofit_in, size_in, preset_in,
                    rot_in, dist_in, noise_in, seed_in, run_att_in,
                ]
                gen_outputs = [word_in, clean_out, att_out, info_out, att_table_out]
                gen_btn.click(generate_and_attack, gen_inputs, gen_outputs)
                app.load(generate_and_attack, gen_inputs, gen_outputs)

            # ---------------- TAB 2 ----------------
            with gr.Tab("2. Human CAPTCHA Challenge"):
                ch_state = gr.State(
                    {"word": None, "font": None, "recipe": None, "answered": False, "correct": 0, "total": 0, "img": None}
                )
                with gr.Row():
                    ch_source = gr.Radio(
                        ["Live Generator", "Saved Clean Dataset"],
                        value="Live Generator",
                        label="CAPTCHA Source",
                    )
                    ch_font = gr.Dropdown(font_choices, value="Random", label="Font")
                    ch_preset = gr.Dropdown(list(PRESET_RECIPES.keys()), value=DEFAULT_PRESET, label="Attack Setting")

                ch_meta = gr.Markdown()
                ch_img = gr.Image(type="pil", label="Type the Arabic word shown below", height=170, interactive=False)
                ch_ans = gr.Textbox(label="Your Answer", rtl=True, placeholder="اكتب الكلمة هنا")
                with gr.Row():
                    ch_check_btn = gr.Button("Check Answer", variant="primary")
                    ch_new_btn = gr.Button("New CAPTCHA")
                ch_result = gr.Markdown()
                ch_score = gr.Markdown(_score_text(0, 0))
                ch_att_df = gr.Dataframe(
                    headers=["Image", "Attacker", "Prediction", "Status"],
                    interactive=False,
                    label="How Automated Attackers Performed on This CAPTCHA",
                )

                ch_new_btn.click(
                    new_challenge,
                    [ch_source, ch_font, ch_preset, ch_state],
                    [ch_img, ch_ans, ch_result, ch_meta, ch_state],
                )
                ch_ans.submit(check_challenge, [ch_ans, ch_state], [ch_result, ch_score, ch_att_df, ch_state])
                ch_check_btn.click(check_challenge, [ch_ans, ch_state], [ch_result, ch_score, ch_att_df, ch_state])
                ch_preset.change(
                    reset_challenge,
                    [ch_source, ch_font, ch_preset, ch_state],
                    [ch_img, ch_ans, ch_result, ch_score, ch_meta, ch_att_df, ch_state],
                )
                ch_source.change(
                    reset_challenge,
                    [ch_source, ch_font, ch_preset, ch_state],
                    [ch_img, ch_ans, ch_result, ch_score, ch_meta, ch_att_df, ch_state],
                )
                app.load(
                    reset_challenge,
                    [ch_source, ch_font, ch_preset, ch_state],
                    [ch_img, ch_ans, ch_result, ch_score, ch_meta, ch_att_df, ch_state],
                )

            # ---------------- TAB 3 ----------------
            with gr.Tab("3. Batch Dataset Generator"):
                with gr.Row():
                    b_n = gr.Slider(4, 200, value=16, step=4, label="Number of CAPTCHAs to Generate")
                    b_font = gr.Dropdown(font_choices, value="Random", label="Font")
                    b_preset = gr.Dropdown(preset_choices, value=DEFAULT_PRESET, label="Perturbation Preset")
                with gr.Row():
                    b_rot = gr.Slider(0.0, 1.0, value=0.4, step=0.05, label="Rotation")
                    b_dist = gr.Slider(0.0, 1.0, value=0.6, step=0.05, label="Distortion")
                    b_noise = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Noise")
                    b_seed = gr.Number(value=42, precision=0, label="Seed")
                b_btn = gr.Button("Generate Batch & Export ZIP", variant="primary")
                b_msg = gr.Markdown()
                b_gallery = gr.Gallery(columns=4, height="auto", label="Preview (up to 16 generated images)")
                b_zip = gr.File(label="Download Generated Dataset (.zip)")

                b_preset.change(on_preset_change, [b_preset], [b_rot, b_dist, b_noise])
                b_btn.click(
                    run_batch_generation,
                    [b_n, b_font, b_preset, b_rot, b_dist, b_noise, b_seed],
                    [b_gallery, b_msg, b_zip],
                )

            # ---------------- TAB 4 ----------------
            with gr.Tab("4. Survey & Benchmark Results"):
                gr.Markdown(
                    "Post-survey analysis combining the 23-participant human study (`data/survey_responses.csv`) "
                    "with Tesseract OCR rates and Security-vs-Readability trade-off (`security * readability / 5`)."
                )
                s_btn = gr.Button("Refresh Survey & Benchmark Data")
                s_plot = gr.Plot(label="Security vs. Readability Trade-off")
                s_summary = gr.Dataframe(label="Summary by Attack Setting", interactive=False)
                s_by_font = gr.Dataframe(label="Breakdown by Setting & Font", interactive=False)

                s_btn.click(refresh_survey_dashboard, None, [s_summary, s_by_font, s_plot])
                app.load(refresh_survey_dashboard, None, [s_summary, s_by_font, s_plot])

    return app


if __name__ == "__main__":
    interface = build_interface()
    interface.launch()
