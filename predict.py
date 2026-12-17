"""Predict the digit in your own image (e.g. drawn in Paint).

    python predict.py my_digit.png

Works with black-on-white or white-on-black images. The image is cropped to the
digit, resized to fit in a 20x20 box and centred in 28x28 by its centre of mass
- that's how the MNIST digits were made, and skipping it makes accuracy on
real drawings MUCH worse.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from nn import build_mlp

MODEL_PATH = Path(__file__).parent / "models" / "mlp_best.npz"


def preprocess(img):
    a = np.asarray(img.convert("L"), dtype=np.float32) / 255
    if a.mean() > 0.5:          # white background -> invert
        a = 1 - a
    a[a < 0.15] = 0
    ys, xs = np.nonzero(a)
    if len(ys) == 0:
        raise ValueError("image looks empty")
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = a.shape
    scale = 20 / max(h, w)
    small = Image.fromarray((a * 255).astype(np.uint8)).resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    small = np.asarray(small, dtype=np.float32) / 255

    out = np.zeros((28, 28), dtype=np.float32)
    h, w = small.shape
    top, left = (28 - h) // 2, (28 - w) // 2
    out[top:top + h, left:left + w] = small
    # shift so the centre of mass is in the middle
    cy, cx = np.array(np.nonzero(out)).mean(axis=1) if out.any() else (14, 14)
    out = np.roll(out, (int(round(14 - cy)), int(round(14 - cx))), axis=(0, 1))
    return out.reshape(1, 784)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if not MODEL_PATH.exists():
        sys.exit("no trained model - run `python train.py` first")
    model = build_mlp(dropout=0.2).load(MODEL_PATH)
    x = preprocess(Image.open(sys.argv[1]))
    probs = model.predict_proba(x)[0]
    top3 = np.argsort(probs)[::-1][:3]
    print(f"prediction: {top3[0]}  ({probs[top3[0]]:.1%})")
    print("top 3:", ", ".join(f"{d} ({probs[d]:.1%})" for d in top3))


if __name__ == "__main__":
    main()
