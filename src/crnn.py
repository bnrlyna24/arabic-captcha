"""CRNN (CNN + BiLSTM + CTC) attacker for the Arabic CAPTCHAs.

Use after training (see train_crnn.py):

    import crnn
    reader = crnn.CRNNReader("models/crnn_clean.pt")
    preds  = reader.predict(list_of_PIL_images)
    rate, char_acc, security = crnn.crnn_rate(images, labels, reader)

crnn_rate mirrors ocr.ocr_rate, so the existing tables and curves can be
rerun by swapping the scorer.
"""
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

try:
    from .crnn_text import (decode, edit_distance, encode, make_char2idx, normalize)
except ImportError:  # imported as a top-level module from src/
    from crnn_text import (decode, edit_distance, encode, make_char2idx, normalize)

H, W = 64, 192          # network input; a 200x70 CAPTCHA is resized to this
T = W // 4              # time steps fed to CTC (48), plenty for words of <= 7 letters


def preprocess(img):
    """PIL image (any mode) -> float tensor (1, H, W) in [-1, 1]."""
    a = np.asarray(img.convert("L").resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    return torch.from_numpy((a - 0.5) / 0.5).unsqueeze(0)


class CRNN(nn.Module):
    def __init__(self, n_chars, hidden=128):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

        self.cnn = nn.Sequential(
            *block(1, 64), nn.MaxPool2d(2),                    # 32 x 96
            *block(64, 128), nn.MaxPool2d(2),                  # 16 x 48
            *block(128, 256), *block(256, 256), nn.MaxPool2d((2, 1)),   # 8 x 48
            *block(256, 256), nn.MaxPool2d((2, 1)),            # 4 x 48
        )
        self.proj = nn.Linear(256 * (H // 16), 256)
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.2)
        self.fc = nn.Linear(2 * hidden, n_chars + 1)           # +1 = CTC blank (index 0)

    def forward(self, x):                                      # x: (B, 1, H, W)
        f = self.cnn(x)                                        # (B, C, h, T)
        b, c, h, t = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, t, c * h)         # (B, T, C*h)
        f = torch.relu(self.proj(f))
        f, _ = self.rnn(f)
        return self.fc(f)                                      # (B, T, n_chars + 1) logits


# ---------------------------------------------------------------- training data
def apply_random_attacks(img, rng, kinds, perturb_fn, max_chain=2):
    """Apply 1..max_chain random attacks at random strength (an attacker who knows the attack family)."""
    n = rng.randint(1, max_chain)
    for kind in rng.sample(list(kinds), k=min(n, len(kinds))):
        img = perturb_fn(img, kind, rng.random(), rng.randrange(2 ** 31))
    return img


class SyntheticCaptchas(torch.utils.data.Dataset):
    """Generates CAPTCHAs on the fly. Same (seed, epoch, idx) -> same sample."""

    def __init__(self, render, fonts, source, charset, size, perturb_fn=None,
                 kinds=(), perturb_prob=0.0, seed=0):
        self.render, self.fonts, self.source = render, list(fonts), source
        self.charset, self.char2idx = charset, make_char2idx(charset)
        self.size, self.perturb_fn, self.kinds = size, perturb_fn, list(kinds)
        self.perturb_prob, self.seed, self.epoch = perturb_prob, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rng = random.Random((self.seed * 1_000_003 + self.epoch) * 10_000_019 + idx)
        word = self.source.sample(rng)
        img = self.render(word, rng.choice(self.fonts), font_size=rng.randint(32, 40))
        if self.perturb_fn is not None and rng.random() < self.perturb_prob:
            img = apply_random_attacks(img, rng, self.kinds, self.perturb_fn)
        return preprocess(img), torch.tensor(encode(word, self.char2idx), dtype=torch.long), normalize(word)


def collate(batch):
    xs, ts, words = zip(*batch)
    return (torch.stack(xs), torch.cat(ts),
            torch.tensor([len(t) for t in ts], dtype=torch.long), list(words))


# -------------------------------------------------------------------- inference
class CRNNReader:
    """Loads a checkpoint written by train_crnn.py and reads PIL images."""

    def __init__(self, ckpt_path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ckpt_path, map_location=self.device)
        self.charset = ck["charset"]
        self.model = CRNN(len(self.charset), ck["config"].get("hidden", 128)).to(self.device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, images, batch_size=128):
        out = []
        for i in range(0, len(images), batch_size):
            x = torch.stack([preprocess(im) for im in images[i:i + batch_size]]).to(self.device)
            ids = self.model(x).argmax(2).cpu().tolist()
            out += [decode(row, self.charset) for row in ids]
        return out


def crnn_rate(images, labels, reader):
    """Returns (ocr_rate, char_accuracy, security_index), like ocr.ocr_rate.

    ocr_rate = exact match after normalize(); char_accuracy = mean(1 - edit
    distance / label length), floored at 0. If ocr.py defines character
    accuracy differently, change the line below so the tables are comparable.
    """
    preds = reader.predict(images)
    gold = [normalize(l) for l in labels]
    exact = float(np.mean([p == g for p, g in zip(preds, gold)]))
    char = float(np.mean([max(0.0, 1 - edit_distance(p, g) / max(len(g), 1)) for p, g in zip(preds, gold)]))
    return exact, char, 1 - exact
