"""Prove the Reversible Faithful Net properties on a real structured task.

Task: synthetic tabular classification with KNOWN additive feature effects, so we
can also check the net recovers the true structure. Reproducible, no downloads.

Claims tested (each can FAIL, reported honestly):
 1. EXACT faithfulness: contributions + bias reconstruct the logit (~1e-9).
 2. REVERSIBLE explanation: inverse of contributions reconstructs the input.
 3. SELF-CERTIFYING lie-detection: a forged explanation fails to reconstruct x;
    an opaque MLP + post-hoc attribution CANNOT offer this guarantee.
 4. COMPETITIVE accuracy vs a same-size opaque MLP.
 5. FAITHFULNESS GAP head-to-head: RFN gap == 0; opaque+SHAP-ish gap > 0.
"""
from __future__ import annotations
import json
import numpy as np
from rfn import RFN
from train import train, OpaqueMLP, softmax


def make_task(n=1500, seed=1):
    """3-class task with known monotone additive structure + mild noise."""
    rng = np.random.default_rng(seed)
    nf = 5
    X = rng.normal(0, 1, (n, nf))
    # true additive logits (monotone per feature -> RFN's inductive bias fits)
    L = np.zeros((n, 3))
    L[:, 0] = 1.5*X[:,0] - 1.0*X[:,1] + 0.5*X[:,2]
    L[:, 1] = -1.0*X[:,0] + 1.2*X[:,3]
    L[:, 2] = 0.8*X[:,1] + 0.9*X[:,4] - 0.4*X[:,2]
    L += rng.normal(0, 0.3, L.shape)
    y = np.argmax(L, 1)
    ntr = int(0.7*n)
    return (X[:ntr], y[:ntr]), (X[ntr:], y[ntr:]), nf


def gap_rfn(model, X):
    """Faithfulness gap for RFN: |Σ contributions + bias - logit|. Should be ~0."""
    logits = model.logits(X)
    expl = model.explain(X)
    worst = 0.0
    for c in range(model.nc):
        recon = expl[c].sum(1) + model.bias[c]
        worst = max(worst, np.abs(recon - logits[:, c]).max())
    return worst


def gap_opaque_posthoc(mlp, X):
    """Post-hoc 'attribution' for the opaque MLP: a linear (gradient x input)
    surrogate — the standard cheap explanation. Its sum does NOT equal the logit
    => nonzero faithfulness gap (the explanation misrepresents the computation).
    """
    # gradient of logit wrt input via finite diff (small), times input
    eps = 1e-4
    base = mlp.logits(X)
    worst = 0.0
    nc = base.shape[1]
    attties = np.zeros((X.shape[0], X.shape[1], nc))
    for j in range(X.shape[1]):
        Xp = X.copy(); Xp[:, j] += eps
        grad_j = (mlp.logits(Xp) - base) / eps      # (n, nc)
        attties[:, j, :] = grad_j * X[:, j][:, None]
    for c in range(nc):
        recon = attties[:, :, c].sum(1)             # grad*input attribution sum
        # compare to (logit - logit_at_zero) which is what attribution claims to explain
        worst = max(worst, np.abs(recon - (base[:, c] - mlp.logits(np.zeros_like(X))[:, c])).max())
    return worst


def main():
    print("=" * 68)
    print(" REVERSIBLE FAITHFUL NET — proof experiment")
    print("=" * 68)
    (Xtr, ytr), (Xte, yte), nf = make_task()

    rfn = RFN(nf, 3, n_knots=4, seed=0)
    train(rfn, Xtr, ytr, epochs=400, verbose=True)
    rfn_acc = (rfn.predict(Xte) == yte).mean()

    mlp = OpaqueMLP(nf, 3, hidden=8, seed=0)
    mlp.train(Xtr, ytr, epochs=400)
    mlp_acc = (mlp.predict(Xte) == yte).mean()

    print(f"\n params: RFN={rfn.n_params()}  opaqueMLP={mlp.n_params()}")
    print(f" accuracy: RFN={rfn_acc:.3f}  opaqueMLP={mlp_acc:.3f}")

    # [1] exact faithfulness
    g1 = gap_rfn(rfn, Xte)
    print(f"\n [1] EXACT faithfulness gap (RFN): {g1:.2e}  "
          f"({'PASS' if g1 < 1e-7 else 'FAIL'})")

    # [2] reversible explanation: reconstruct input from contributions
    expl = rfn.explain(Xte)
    # use class 0's contributions to reconstruct x
    xrec = rfn.reconstruct_input(expl[0], 0)
    rec_err = np.abs(xrec - Xte).max()
    print(f" [2] REVERSIBLE explanation recon error: {rec_err:.2e}  "
          f"({'PASS' if rec_err < 1e-4 else 'FAIL'})")

    # [3] self-certifying lie detection: forge an explanation, see it fail to invert
    forged = expl[0].copy()
    forged[:, 1] *= 1.5   # claim feature 1 mattered 50% more than it did (a lie)
    xforge = rfn.reconstruct_input(forged, 0)
    lie_signal = np.abs(xforge - Xte).max()
    caught = lie_signal > 1e-2  # the lie shows up as a reconstruction mismatch
    print(f" [3] LIE-DETECTION: forged explanation -> reconstruction mismatch "
          f"{lie_signal:.3f}  ({'CAUGHT' if caught else 'missed'})")
    print(f"     (opaque MLP + post-hoc attribution has NO inverse -> cannot")
    print(f"      offer this check at all -> a lie there is undetectable by construction)")

    # [4]+[5] accuracy margin + faithfulness gap head-to-head
    g_opaque = gap_opaque_posthoc(mlp, Xte)
    print(f"\n [4] accuracy margin: RFN {rfn_acc:.3f} vs opaque {mlp_acc:.3f} "
          f"(diff {rfn_acc-mlp_acc:+.3f})")
    print(f" [5] FAITHFULNESS GAP head-to-head:")
    print(f"     RFN (exact)         : {g1:.2e}")
    print(f"     opaque MLP (post-hoc): {g_opaque:.3e}   <- nonzero = the 'lie' room")

    # verdict
    print("\n" + "=" * 68)
    ok = (g1 < 1e-7 and rec_err < 1e-4 and caught and
          rfn_acc >= mlp_acc - 0.07 and g_opaque > 1e-3)
    print(" VERDICT:")
    print(f"   exact faithfulness (gap~0)           : {g1 < 1e-7}")
    print(f"   explanation reversible (recovers x)  : {rec_err < 1e-4}")
    print(f"   lies are caught by reversibility     : {caught}")
    print(f"   competitive accuracy (within 7pts)   : {rfn_acc >= mlp_acc-0.07}")
    print(f"   opaque baseline HAS a faithfulness gap: {g_opaque > 1e-3}")
    print(f"\n   RFN DEMONSTRATED: {ok}")
    print("=" * 68)

    with open("../results/rfn_results.json", "w") as f:
        json.dump({"rfn_params": int(rfn.n_params()), "mlp_params": int(mlp.n_params()),
                   "rfn_acc": float(rfn_acc), "mlp_acc": float(mlp_acc),
                   "exact_gap": float(g1), "recon_err": float(rec_err),
                   "lie_signal": float(lie_signal), "opaque_gap": float(g_opaque),
                   "demonstrated": bool(ok)}, f, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
