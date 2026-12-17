import numpy as np

from .layers import Dense, Dropout, ReLU
from .losses import softmax, softmax_cross_entropy


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def train(self):
        for l in self.layers:
            l.training = True

    def eval(self):
        for l in self.layers:
            l.training = False

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, grad):
        for l in reversed(self.layers):
            grad = l.backward(grad)
        return grad

    def train_step(self, x, y, optimizer):
        logits = self.forward(x)
        loss, grad = softmax_cross_entropy(logits, y)
        self.backward(grad)
        optimizer.step()
        return loss, (logits.argmax(1) == y).mean()

    def predict_proba(self, x, batch_size=2000):
        self.eval()
        out = [softmax(self.forward(x[i:i + batch_size])) for i in range(0, len(x), batch_size)]
        return np.vstack(out)

    def predict(self, x):
        return self.predict_proba(x).argmax(1)

    def evaluate(self, x, y):
        self.eval()
        logits = np.vstack([self.forward(x[i:i + 2000]) for i in range(0, len(x), 2000)])
        loss, _ = softmax_cross_entropy(logits, y)
        return loss, (logits.argmax(1) == y).mean()

    # --- saving / loading ---------------------------------------------------
    def save(self, path):
        arrays = {}
        for i, l in enumerate(self.layers):
            for k, p in l.params.items():
                arrays[f"{i}_{k}"] = p
        np.savez_compressed(path, **arrays)

    def load(self, path):
        data = np.load(path)
        for i, l in enumerate(self.layers):
            for k in l.params:
                l.params[k] = data[f"{i}_{k}"]
        return self


def build_mlp(sizes=(784, 256, 128, 10), dropout=0.2, seed=0):
    """784 -> 256 -> 128 -> 10 with ReLU and dropout between hidden layers."""
    rng = np.random.default_rng(seed)
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(Dense(a, b, rng))
        if i < len(sizes) - 2:  # no activation after the output layer
            layers.append(ReLU())
            if dropout:
                layers.append(Dropout(dropout, rng))
    return Sequential(layers)
