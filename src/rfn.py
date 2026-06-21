"""Reversible Faithful Net (RFN) — the core.

logit_c(x) = bias_c + Σ_i w[c,i] * g_i,   where g_i = φ_i(x_i)

φ_i is a STRICTLY MONOTONIC (hence invertible) 1-D shape function, so:
  - g_i = φ_i(x_i)          (forward feature transform)
  - x_i = φ_i^{-1}(g_i)     (exact inverse -> reconstruct input from explanation)

The per-feature contributions are  c_i = w[c,i] * g_i. They:
  (a) sum to the logit exactly  -> EXACT faithfulness, and
  (b) invert (via g_i = c_i / w[c,i], then φ^{-1}) to recover x -> REVERSIBLE
      explanation. A false explanation fails to reconstruct x.

We implement φ_i as a small monotonic spline: φ_i(x) = a_i*x + Σ_k b_{i,k}*softplus(x - t_k)
with b_{i,k} >= 0 and a_i > 0  =>  strictly increasing => invertible. Inverse by
1-D bisection (monotonic, so exact to tolerance).

Pure numpy. Tiny by design.
"""
from __future__ import annotations
import numpy as np


def softplus(z):
    return np.logaddexp(0.0, z)


class MonotoneShape:
    """Strictly-increasing 1-D function φ(x) = a*x + Σ_k b_k softplus(x - t_k).

    a > 0 and b_k >= 0 guarantee strict monotonicity => invertibility.
    """
    def __init__(self, knots, rng):
        self.t = np.asarray(knots, dtype=np.float64)
        # parameterize a = softplus(a_raw)+eps (>0), b_k = softplus(b_raw) (>=0)
        self.a_raw = rng.normal(0, 0.1)
        self.b_raw = rng.normal(-1.0, 0.1, size=len(self.t))

    @property
    def a(self):
        return softplus(self.a_raw) + 1e-3

    @property
    def b(self):
        return softplus(self.b_raw)

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        out = self.a * x
        # broadcast over knots
        out = out + (self.b[None, :] * softplus(x[:, None] - self.t[None, :])).sum(1)
        return out

    def inverse(self, g, lo=-1e3, hi=1e3, iters=100):
        """Exact inverse by bisection (φ strictly increasing => unique root)."""
        g = np.asarray(g, dtype=np.float64)
        a = np.full_like(g, lo, dtype=np.float64)
        b = np.full_like(g, hi, dtype=np.float64)
        for _ in range(iters):
            m = 0.5 * (a + b)
            fm = self.__call__(m)
            too_low = fm < g          # φ(m) below target -> root is to the right
            a = np.where(too_low, m, a)   # raise lower bound
            b = np.where(too_low, b, m)   # else lower the upper bound
        return 0.5 * (a + b)


class RFN:
    def __init__(self, n_features, n_classes, n_knots=4, seed=0):
        self.rng = np.random.default_rng(seed)
        self.nf, self.nc = n_features, n_classes
        knots = np.linspace(-2, 2, n_knots)
        self.shapes = [MonotoneShape(knots, self.rng) for _ in range(n_features)]
        self.W = self.rng.normal(0, 0.3, size=(n_classes, n_features))
        self.bias = np.zeros(n_classes)

    # ---- forward ----
    def features(self, X):
        """g[:, i] = φ_i(X[:, i]) for all rows."""
        cols = [self.shapes[i](X[:, i]) for i in range(self.nf)]
        return np.stack(cols, axis=1)

    def contributions(self, X, c):
        """Per-feature contributions to class c: shape (N, n_features)."""
        g = self.features(X)
        return g * self.W[c][None, :]

    def logits(self, X):
        g = self.features(X)
        return g @ self.W.T + self.bias[None, :]

    def predict(self, X):
        return np.argmax(self.logits(X), axis=1)

    # ---- the faithful explanation (exact) ----
    def explain(self, X):
        """Return contributions per class: dict c -> (N, nf) array.
        These SUM (+bias) to the logits exactly — that's the faithfulness."""
        g = self.features(X)
        return {c: g * self.W[c][None, :] for c in range(self.nc)}

    # ---- reversibility: reconstruct input from the explanation ----
    def reconstruct_input(self, contributions_c, c):
        """Given the contributions for class c, recover X exactly.

        c_i = w[c,i]*g_i  =>  g_i = c_i/w[c,i]  =>  x_i = φ_i^{-1}(g_i).
        A false/forged explanation will NOT reconstruct the real input.
        """
        contributions_c = np.asarray(contributions_c, dtype=np.float64)
        g = contributions_c / self.W[c][None, :]
        cols = [self.shapes[i].inverse(g[:, i]) for i in range(self.nf)]
        return np.stack(cols, axis=1)

    def n_params(self):
        p = self.W.size + self.bias.size
        for s in self.shapes:
            p += 1 + len(s.b)  # a_raw + b_raw[]
        return p
