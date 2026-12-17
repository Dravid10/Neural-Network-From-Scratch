import numpy as np


def softmax(logits):
    # subtract the row max first, otherwise exp() overflows for big logits
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def softmax_cross_entropy(logits, y):
    """Returns (mean loss, gradient wrt logits).

    Doing softmax + cross-entropy together gives the nice gradient
    (probs - one_hot) / batch_size, and is more stable than doing them separately.
    """
    n = logits.shape[0]
    probs = softmax(logits)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1
    return loss, grad / n
