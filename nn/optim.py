import numpy as np


class SGD:
    def __init__(self, layers, lr=0.1, momentum=0.9, weight_decay=0.0):
        self.layers = [l for l in layers if l.params]
        self.lr, self.momentum, self.wd = lr, momentum, weight_decay
        self.v = [{k: np.zeros_like(p) for k, p in l.params.items()} for l in self.layers]

    def step(self):
        for layer, v in zip(self.layers, self.v):
            for k, p in layer.params.items():
                g = layer.grads[k]
                if self.wd and k == "W":
                    g = g + self.wd * p
                v[k] = self.momentum * v[k] - self.lr * g
                p += v[k]


class Adam:
    def __init__(self, layers, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.layers = [l for l in layers if l.params]
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, beta1, beta2, eps, weight_decay
        self.m = [{k: np.zeros_like(p) for k, p in l.params.items()} for l in self.layers]
        self.v = [{k: np.zeros_like(p) for k, p in l.params.items()} for l in self.layers]
        self.t = 0

    def step(self):
        self.t += 1
        for layer, m, v in zip(self.layers, self.m, self.v):
            for k, p in layer.params.items():
                g = layer.grads[k]
                if self.wd and k == "W":
                    g = g + self.wd * p
                m[k] = self.b1 * m[k] + (1 - self.b1) * g
                v[k] = self.b2 * v[k] + (1 - self.b2) * g * g
                # bias correction - m and v start at 0 so early estimates are too small
                m_hat = m[k] / (1 - self.b1 ** self.t)
                v_hat = v[k] / (1 - self.b2 ** self.t)
                p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
