"""Train the from-scratch MLP on MNIST.

    python train.py                          # defaults: Adam, 20 epochs
    python train.py --optimizer sgd --lr 0.05 --epochs 10
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import load_mnist
from nn import SGD, Adam, build_mlp

ROOT = Path(__file__).parent


def iterate_minibatches(x, y, batch_size, rng):
    idx = rng.permutation(len(x))
    for i in range(0, len(x), batch_size):
        b = idx[i:i + batch_size]
        yield x[b], y[b]


def train(args, data, verbose=True):
    rng = np.random.default_rng(args.seed)
    model = build_mlp(sizes=[784, *args.hidden, 10], dropout=args.dropout, seed=args.seed)
    if args.optimizer == "adam":
        opt = Adam(model.layers, lr=args.lr, weight_decay=args.weight_decay)
    else:
        opt = SGD(model.layers, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)

    x_tr, y_tr = data["train"]
    x_val, y_val = data["val"]
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_epoch = 0, 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        losses, accs = [], []
        for xb, yb in iterate_minibatches(x_tr, y_tr, args.batch_size, rng):
            loss, acc = model.train_step(xb, yb, opt)
            losses.append(loss)
            accs.append(acc)
        val_loss, val_acc = model.evaluate(x_val, y_val)

        hist["train_loss"].append(float(np.mean(losses)))
        hist["train_acc"].append(float(np.mean(accs)))
        hist["val_loss"].append(float(val_loss))
        hist["val_acc"].append(float(val_acc))

        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            if args.save:
                model.save(ROOT / "models" / "mlp_best.npz")

        # simple step decay, halve the LR every few epochs
        if epoch % args.decay_every == 0:
            opt.lr *= 0.5

        if verbose:
            print(f"epoch {epoch:2d}  loss {np.mean(losses):.4f}  train acc {np.mean(accs):.4f}  "
                  f"val loss {val_loss:.4f}  val acc {val_acc:.4f}  ({time.time() - t0:.1f}s)")

    if args.save:
        model.load(ROOT / "models" / "mlp_best.npz")
    return model, hist, best_epoch


def plot_history(hist, path):
    epochs = range(1, len(hist["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(epochs, hist["train_loss"], label="train")
    a1.plot(epochs, hist["val_loss"], label="validation")
    a1.set(title="Loss", xlabel="epoch")
    a1.legend()
    a2.plot(epochs, np.array(hist["train_acc"]) * 100, label="train")
    a2.plot(epochs, np.array(hist["val_acc"]) * 100, label="validation")
    a2.set(title="Accuracy (%)", xlabel="epoch", ylim=(94, 100.2))
    a2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_mistakes(model, x, y, path, n=24):
    probs = model.predict_proba(x)
    pred = probs.argmax(1)
    wrong = np.where(pred != y)[0]
    # show the ones the model was most confident about - the interesting failures
    wrong = wrong[np.argsort(-probs[wrong, pred[wrong]])][:n]
    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(x[i].reshape(28, 28), cmap="gray_r")
        ax.set_title(f"pred {pred[i]} / true {y[i]}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Most confident mistakes on the test set")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_confusion(y, pred, path):
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y, pred), 1)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.imshow(np.log1p(cm), cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if i == j else "black")
    ax.set(xticks=range(10), yticks=range(10), xlabel="predicted", ylabel="true",
           title="Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--decay-every", type=int, default=6)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-save", dest="save", action="store_false")
    return p.parse_args(argv)


def main():
    args = parse_args()
    data = load_mnist(seed=args.seed)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "images").mkdir(exist_ok=True)

    model, hist, best_epoch = train(args, data)

    x_test, y_test = data["test"]
    test_loss, test_acc = model.evaluate(x_test, y_test)
    pred = model.predict(x_test)
    print(f"\nbest val epoch: {best_epoch}   TEST accuracy: {test_acc:.4f}  "
          f"({int((pred != y_test).sum())} mistakes out of {len(y_test)})")

    plot_history(hist, ROOT / "images" / "training_curves.png")
    plot_mistakes(model, x_test, y_test, ROOT / "images" / "mistakes.png")
    plot_confusion(y_test, pred, ROOT / "images" / "confusion_matrix.png")

    n_params = sum(p.size for l in model.layers for p in l.params.values())
    results = {"config": vars(args), "n_params": int(n_params), "best_epoch": best_epoch,
               "test_accuracy": round(float(test_acc), 4), "test_loss": round(float(test_loss), 4),
               "history": hist}
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
