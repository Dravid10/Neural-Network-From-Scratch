"""The most important test here is the gradient check: if backprop has a bug,
the network often still trains a bit, so you don't notice. Comparing against
numerical gradients catches it."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nn import SGD, Adam, Dense, ReLU, Sequential, build_mlp, softmax, softmax_cross_entropy  # noqa: E402


def numerical_grad(f, param, eps=1e-6):
    grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = param[i]
        param[i] = old + eps
        plus = f()
        param[i] = old - eps
        minus = f()
        param[i] = old
        grad[i] = (plus - minus) / (2 * eps)
    return grad


def test_softmax_rows_sum_to_one_and_stable():
    p = softmax(np.array([[1000.0, 1000.0, 1000.0], [1.0, 2.0, 3.0]]))
    assert np.allclose(p.sum(1), 1)
    assert np.allclose(p[0], 1 / 3)


def test_cross_entropy_gradient():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(4, 5))
    y = np.array([0, 3, 1, 4])
    _, grad = softmax_cross_entropy(logits, y)
    num = numerical_grad(lambda: softmax_cross_entropy(logits, y)[0], logits)
    assert np.allclose(grad, num, atol=1e-6)


def test_backprop_matches_numerical_gradients():
    rng = np.random.default_rng(0)
    model = Sequential([Dense(6, 5, rng), ReLU(), Dense(5, 4, rng), ReLU(), Dense(4, 3, rng)])
    x = rng.normal(size=(8, 6))
    y = rng.integers(0, 3, 8)

    def loss():
        return softmax_cross_entropy(model.forward(x), y)[0]

    _, g = softmax_cross_entropy(model.forward(x), y)
    model.backward(g)
    for layer in model.layers:
        for k, p in layer.params.items():
            num = numerical_grad(loss, p)
            rel_err = np.abs(num - layer.grads[k]).max() / (np.abs(num).max() + 1e-12)
            assert rel_err < 1e-5, f"bad gradient for {k}: rel err {rel_err}"


def test_dropout_is_off_in_eval_mode():
    model = build_mlp(sizes=(10, 8, 3), dropout=0.5, seed=0)
    x = np.ones((2, 10))
    model.eval()
    assert np.allclose(model.forward(x), model.forward(x))


@pytest.mark.parametrize("opt_cls,kw", [(SGD, {"lr": 0.5}), (Adam, {"lr": 0.05})])
def test_can_overfit_tiny_dataset(opt_cls, kw):
    # a working net + optimizer should be able to memorise 20 random points
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 10))
    y = rng.integers(0, 3, 20)
    model = build_mlp(sizes=(10, 32, 3), dropout=0.0, seed=0)
    opt = opt_cls(model.layers, **kw)
    for _ in range(300):
        model.train_step(x, y, opt)
    assert model.evaluate(x, y)[1] == 1.0


def test_save_and_load_roundtrip(tmp_path):
    a = build_mlp(sizes=(10, 8, 3), seed=1)
    a.save(tmp_path / "m.npz")
    b = build_mlp(sizes=(10, 8, 3), seed=2).load(tmp_path / "m.npz")
    x = np.random.default_rng(0).normal(size=(4, 10))
    assert np.allclose(a.predict_proba(x), b.predict_proba(x))
