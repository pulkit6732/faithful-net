"""Train RFN with exact gradients (numpy). Cross-entropy classification.

The model: logit = G @ W^T + bias, with G[:,i] = φ_i(x_i).
Gradients:
  - wrt W, bias: standard softmax/CE gradient (G is the feature matrix).
  - wrt shape params (a_raw, b_raw_k): chain rule through G. φ is smooth, so the
    derivatives are closed-form (softplus' = sigmoid).
We alternate: optimise W,bias (fast), then nudge shape params. Tiny model, so
this converges quickly and stays fully deterministic + inspectable.
"""
from __future__ import annotations
import numpy as np
from rfn import RFN, softplus

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)

def ce_loss(P, y):
    n = len(y)
    return -np.log(P[np.arange(n), y] + 1e-12).mean()


def train(model: RFN, X, y, epochs=300, lr_w=0.2, lr_shape=0.05, verbose=False):
    n, nf = X.shape
    nc = model.nc
    Y = np.zeros((n, nc)); Y[np.arange(n), y] = 1.0

    for ep in range(epochs):
        # forward
        G = model.features(X)                      # (n, nf)
        logits = G @ model.W.T + model.bias[None]  # (n, nc)
        P = softmax(logits)
        dlogits = (P - Y) / n                       # (n, nc)

        # grad W, bias
        gW = dlogits.T @ G                          # (nc, nf)
        gb = dlogits.sum(0)
        model.W -= lr_w * gW
        model.bias -= lr_w * gb

        # grad wrt G then shape params: dL/dG = dlogits @ W  (n, nf)
        dG = dlogits @ model.W                      # (n, nf)
        for i in range(nf):
            sh = model.shapes[i]
            xi = X[:, i]
            # φ(x) = a*x + Σ_k b_k softplus(x - t_k)
            # dφ/da = x ; da/da_raw = sigmoid(a_raw)
            # dφ/db_k = softplus(x - t_k) ; db_k/db_raw_k = sigmoid(b_raw_k)
            d_a = xi
            d_b = softplus(xi[:, None] - sh.t[None, :])   # (n, n_knots)
            g_i = dG[:, i]
            grad_a_raw = (g_i * d_a).sum() * sigmoid(sh.a_raw)
            grad_b_raw = (g_i[:, None] * d_b).sum(0) * sigmoid(sh.b_raw)
            sh.a_raw -= lr_shape * grad_a_raw
            sh.b_raw -= lr_shape * grad_b_raw

        if verbose and ep % 50 == 0:
            acc = (model.predict(X) == y).mean()
            print(f"  ep{ep:4d} loss={ce_loss(P,y):.4f} acc={acc:.3f}")
    return model


# ---- a same-size OPAQUE MLP baseline (the 'can lie' control) ----
class OpaqueMLP:
    """One hidden layer tanh MLP, ~matched parameter budget. Opaque: its output
    does NOT decompose into exact per-feature contributions."""
    def __init__(self, nf, nc, hidden, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.4, (nf, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.4, (hidden, nc))
        self.b2 = np.zeros(nc)

    def logits(self, X):
        H = np.tanh(X @ self.W1 + self.b1)
        return H @ self.W2 + self.b2

    def predict(self, X):
        return np.argmax(self.logits(X), 1)

    def n_params(self):
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size

    def train(self, X, y, epochs=300, lr=0.2):
        n = len(y); Y = np.zeros((n, self.W2.shape[1])); Y[np.arange(n), y] = 1
        for _ in range(epochs):
            Z1 = X @ self.W1 + self.b1; H = np.tanh(Z1)
            logits = H @ self.W2 + self.b2; P = softmax(logits)
            dl = (P - Y)/n
            gW2 = H.T @ dl; gb2 = dl.sum(0)
            dH = (dl @ self.W2.T) * (1 - H**2)
            gW1 = X.T @ dH; gb1 = dH.sum(0)
            self.W2 -= lr*gW2; self.b2 -= lr*gb2
            self.W1 -= lr*gW1; self.b1 -= lr*gb1
        return self
