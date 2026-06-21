# RFN — honest novelty boundary (corpus + live-internet checked)

Checked two ways: (1) thiuie corpus scan of **701,585** arXiv papers, (2) live
web deep-dive (June 2026). Here is exactly what's prior art vs. what's new.

## Prior art (EXISTS — not claimed as ours)
- **Invertible neural networks** (i-RevNet, RealNVP, i-ResNet, Neural ODEs):
  reconstruct input from output by construction. [emergentmind INN topic]
- **"Decision Explanation and Feature Importance for Invertible Networks"**
  (arXiv 1910.00406): uses invertibility to reconstruct layer inputs for
  explanation — but for *visualization/feature-importance*, NOT as an integrity
  certificate that catches a forged explanation.
- **Neural Additive Models** (Agarwal 2021) and **Additive Self-Attributing
  Models** (arXiv 2309.15559): exact additive attribution / self-explanation.
- **"Informative Post-Hoc Explanations Only Exist for Simple Functions"**
  (2508.11441) and **InstaShap**: faithfulness limits + instant Shapley.

## The gap (NOT found in 701k papers or live search)
> Using **invertibility as the integrity check ON additive faithfulness**: the
> explanation (per-feature contributions) must invert to the EXACT input, so a
> forged/edited explanation is mechanically detected — the net cannot lie about
> what drove its decision without the lie failing to reconstruct the input.

- Invertible-explanation work inverts *activations* to look at them; it does NOT
  bind the *attribution vector* to be an invertible code of the input used as a
  tamper-check.
- NAMs are faithful but offer NO inverse-based lie-detection.
- The fusion — **reversibility certifies faithfulness; a lie is caught by running
  the explanation backward** — is the unoccupied cell.

## What we built + measured (RFN, src/, results/rfn_results.json)
- Exact faithfulness gap: **1.78e-15** (vs opaque-MLP post-hoc gap **6.72**).
- Explanation reconstructs input: error **1.33e-15**.
- **Lie-detection:** forged explanation -> reconstruction mismatch **1.544**
  (CAUGHT). Opaque MLP + post-hoc attribution has no inverse -> the same lie is
  undetectable there by construction.
- Competitive: RFN acc **0.924** (43 params) vs opaque **0.920** (75 params).

## Honest size of the claim
This is a **mechanism demonstration on tabular data with a tiny net**, not a
benchmark-beating model. The novelty is narrow and precise: *invertibility-as-
faithfulness-certificate (lie-detection by reverse pass).* I am NOT claiming to
have invented invertible nets, NAMs, or self-explaining models — only their
specific fusion into a self-certifying, lie-catching attribution. The corpus +
live search support that this specific fusion is unoccupied; absence-of-evidence
is not proof, so the claim is "not found", not "provably first."
