"""Shared Arabic CAPTCHA generation and adversarial perturbation pipeline."""
import random
from pathlib import Path

import paths  # noqa: F401
from generator import ensure_fonts, load_words, render_captcha
from perturbations import perturb

ROOT = paths.DATASETS_ROOT

PRESET_RECIPES = {
    "Clean (no attack)": [],
    "Distortion 1.0": [("distortion", 1.0)],
    "Rotation 0.6": [("rotation", 0.6)],
    "Noise 1.0": [("noise", 1.0)],
    "Combo: rotation 0.4 + distortion 0.6": [("rotation", 0.4), ("distortion", 0.6)],
    "Combo: rotation 0.3 + distortion 0.8": [("rotation", 0.3), ("distortion", 0.8)],
    "Combo: rotation 0.3 + distortion 0.5 + noise 0.5": [
        ("rotation", 0.3),
        ("distortion", 0.5),
        ("noise", 0.5),
    ],
}

DEFAULT_PRESET = "Combo: rotation 0.4 + distortion 0.6"


def build_recipe(distortion=0.0, rotation=0.0, noise=0.0):
    """Convert individual slider strengths (0..1) into an ordered attack recipe."""
    recipe = []
    if rotation and float(rotation) > 0:
        recipe.append(("rotation", float(rotation)))
    if distortion and float(distortion) > 0:
        recipe.append(("distortion", float(distortion)))
    if noise and float(noise) > 0:
        recipe.append(("noise", float(noise)))
    return recipe


def format_recipe(recipe):
    """Human-readable label for a recipe."""
    if not recipe:
        return "clean"
    return " + ".join(f"{kind} {strength:.2g}" for kind, strength in recipe)


def apply_attack(img, recipe, seed=0):
    """Apply a sequence of (kind, strength) perturbations deterministically."""
    out = img.copy()
    for step_idx, (kind, strength) in enumerate(recipe):
        if strength > 0:
            out = perturb(out, kind, float(strength), seed=int(seed) + 1000 * step_idx)
    return out


def get_available_fonts(fonts_dir=None):
    """Return {font_name: path} for all available fonts."""
    target = str(fonts_dir or paths.FONTS_DIR)
    return ensure_fonts(target)


def get_word_pool(words_path=None):
    """Load the project word list (defaults to 05_DATASETS/data/words.txt)."""
    target = Path(words_path) if words_path else (paths.DATA_DIR / "words.txt")
    return load_words(str(target))


def generate_captcha_pair(
    word,
    font_name=None,
    font_size=None,
    recipe=None,
    seed=None,
    fonts=None,
):
    """Generate a clean CAPTCHA with the project's generator and apply an attack recipe.

    Returns (clean_img, attacked_img, info_dict).
    """
    word = (word or "").strip()
    if not word:
        raise ValueError("Please provide a non-empty Arabic word.")

    fonts = fonts or get_available_fonts()
    if not fonts:
        raise RuntimeError("No Arabic fonts found in fonts/. Run setup_fonts.py first.")

    rng = random.Random(seed)
    chosen_font = font_name if font_name in fonts else rng.choice(sorted(fonts))
    clean_img = render_captcha(word, fonts[chosen_font], noise=0.0, rotate=False, font_size=font_size)

    eff_seed = seed if seed is not None else random.randrange(10**6)
    recipe = list(recipe or [])
    attacked_img = apply_attack(clean_img, recipe, seed=eff_seed)

    info = {
        "word": word,
        "font": chosen_font,
        "font_size": font_size if font_size is not None else "auto (32-40)",
        "recipe": format_recipe(recipe),
        "seed": eff_seed,
    }
    return clean_img, attacked_img, info
