"""Small experiment: how much do momentum and Adam actually help?

Trains the same network (same init, same batches) with three optimizers for a
few epochs and plots validation accuracy.

    python compare_optimizers.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import load_mnist
from nn import SGD, Adam, build_mlp
from train import iterate_minibatches

ROOT = Path(__file__).parent
EPOCHS = 8

CONFIGS = {
    "SGD (lr=0.05)": lambda layers: SGD(layers, lr=0.05, momentum=0.0),
    "SGD + momentum 0.9 (lr=0.01)": lambda layers: SGD(layers, lr=0.01, momentum=0.9),
    "Adam (lr=1e-3)": lambda layers: Adam(layers, lr=1e-3),
}


def main():
    data = load_mnist()
    x_tr, y_tr = data["train"]
    x_val, y_val = data["val"]
    results = {}
    for name, make_opt in CONFIGS.items():
        model = build_mlp(dropout=0.0, seed=0)
        opt = make_opt(model.layers)
        rng = np.random.default_rng(0)
        accs = []
        for epoch in range(EPOCHS):
            model.train()
            for xb, yb in iterate_minibatches(x_tr, y_tr, 128, rng):
                model.train_step(xb, yb, opt)
            accs.append(float(model.evaluate(x_val, y_val)[1]))
        results[name] = accs
        print(f"{name:<30} " + " ".join(f"{a:.4f}" for a in accs))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, accs in results.items():
        ax.plot(range(1, EPOCHS + 1), np.array(accs) * 100, marker="o", ms=3, label=name)
    ax.set(xlabel="epoch", ylabel="validation accuracy (%)", title="Optimizer comparison (no dropout)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "images" / "optimizer_comparison.png", dpi=120)
    (ROOT / "optimizer_comparison.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
