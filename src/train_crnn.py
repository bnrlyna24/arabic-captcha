"""Train the CRNN attacker. Run from the captcha-project folder.

    python train_crnn.py --tag clean  --perturb-prob 0.0      # sees only clean CAPTCHAs
    python train_crnn.py --tag attack --perturb-prob 0.8      # attacker who trains on the attacks

Report both: the first is the naive attacker, the second is the realistic strong one.
Smoke test first (times one epoch):  python train_crnn.py --epochs 1 --epoch-size 2000 --val-size 200
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import glob
import os
import random
import sys
import time

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import paths  # noqa: E402
import crnn                                   # noqa: E402
import crnn_text as T                         # noqa: E402
import generator                              # noqa: E402
import perturbations                          # noqa: E402

# Must be the strings perturbations.perturb(img, kind, strength, seed) accepts.
KINDS = ("distortion", "noise", "rotation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="clean")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--epoch-size", type=int, default=16000)
    ap.add_argument("--val-size", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--perturb-prob", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=0, help="keep 0 on Windows unless it works for you")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--words", default=str(paths.DATA_DIR / "words.txt"), help="the 500 TEST words (never trained on)")
    ap.add_argument("--extra-words", default=str(paths.DATA_DIR / "train_words.txt"), help="optional real words, none of the 500")
    ap.add_argument("--fonts", nargs="*", default=None,
                    help="values passed to generator.render_captcha as `font`; default: files in 05_DATASETS/fonts/")
    ap.add_argument("--out", default=str(paths.MODELS_DIR))
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fonts = a.fonts or sorted(
        glob.glob(os.path.join(str(paths.FONTS_DIR), "**", "*.ttf"), recursive=True)
        + glob.glob(os.path.join(str(paths.FONTS_DIR), "**", "*.otf"), recursive=True)
    )
    if not fonts:
        sys.exit("No fonts found in fonts/. Run `python setup_fonts.py` or pass --fonts.")

    # Pre-flight: fail now, not an hour in.
    probe = generator.render_captcha("قمر", fonts[0], font_size=36)
    for k in KINDS:
        perturbations.perturb(probe, k, 0.5, 0)

    test_words = T.load_words(a.words)
    banned = {T.normalize(w) for w in test_words}
    extra = T.load_words(a.extra_words) if os.path.exists(a.extra_words) else []
    charset = T.build_charset(test_words, extra)
    source = T.WordSource(banned, extra)
    print(f"device={device}  fonts={len(fonts)}  charset={len(charset)}  "
          f"test words banned={len(banned)}  extra real words={len(source.real)}")

    def make(size, prob, seed):
        return crnn.SyntheticCaptchas(generator.render_captcha, fonts, source, charset, size,
                                      perturbations.perturb, KINDS, prob, seed)

    train = make(a.epoch_size, a.perturb_prob, a.seed)
    val_clean = make(a.val_size, 0.0, 10_000 + a.seed)
    val_att = make(a.val_size, 0.8, 20_000 + a.seed) if a.perturb_prob > 0 else None
    dl = torch.utils.data.DataLoader(train, a.batch, shuffle=True, num_workers=a.workers,
                                     collate_fn=crnn.collate, drop_last=True)

    model = crnn.CRNN(len(charset)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    @torch.no_grad()
    def evaluate(ds):
        model.eval()
        ok = n = 0
        loader = torch.utils.data.DataLoader(ds, 128, num_workers=a.workers, collate_fn=crnn.collate)
        for x, _, _, words in loader:
            ids = model(x.to(device)).argmax(2).cpu().tolist()
            for row, w in zip(ids, words):
                ok += T.decode(row, charset) == w
                n += 1
        return ok / n

    os.makedirs(a.out, exist_ok=True)
    best, path = -1.0, os.path.join(a.out, f"crnn_{a.tag}.pt")
    for ep in range(a.epochs):
        train.set_epoch(ep)
        model.train()
        t0, tot = time.time(), 0.0
        for x, tgt, tlen, _ in dl:
            x = x.to(device)
            logp = model(x).log_softmax(2).permute(1, 0, 2)          # (T, B, C)
            ilen = torch.full((x.size(0),), logp.size(0), dtype=torch.long)
            loss = ctc(logp, tgt, ilen, tlen)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item()
        vc = evaluate(val_clean)
        va = evaluate(val_att) if val_att else None
        score = va if va is not None else vc
        msg = f"epoch {ep + 1}/{a.epochs}  loss {tot / len(dl):.3f}  val clean {vc:.1%}"
        msg += f"  val attacked {va:.1%}" if va is not None else ""
        print(msg + f"  ({time.time() - t0:.0f}s)", flush=True)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "charset": charset,
                        "config": {"hidden": 128, "perturb_prob": a.perturb_prob, "epochs": a.epochs,
                                   "seed": a.seed, "val_score": score}}, path)
    print(f"best val {best:.1%} -> {path}")


if __name__ == "__main__":
    main()
