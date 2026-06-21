# Reversible Faithful Net (RFN) — a net that cannot lie, and can prove it

**Date:** 2026-06-15
**The synthesis (connects all 4 directions into ONE object):**
A tiny neural net that is simultaneously:
1. **Faithful-by-construction** — its explanation IS its computation (exact
   additive attribution, zero post-hoc gap). [direction 1]
2. **Reversible** — you can run the explanation BACKWARD to reconstruct the
   input, so the attribution is bound to the data, not a free-floating story.
   [the v1/v2 reversibility work]
3. **Proof-carrying** — emits a checkable certificate that explanation ==
   computation, verifiable without trusting the net. [direction 3]
4. **Beats an LLM exactly where the LLM lies** — same task, measure the
   faithfulness gap: LLM/opaque-MLP > 0, RFN == 0. [direction 2]

## The unthought-of core (why this isn't just NAM)
Neural Additive Models give faithfulness. Reversible nets give invertibility.
**Nobody has fused them so that REVERSIBILITY is the integrity check ON
faithfulness.** The novel move:

> The explanation is a vector of per-feature contributions g_i. In RFN this
> vector is an INVERTIBLE encoding of the input: from (g_1..g_n) you reconstruct
> x exactly. Therefore a FALSE explanation is detectable — it would fail to
> reconstruct the input. Lying isn't just discouraged; it's caught by running the
> explanation in reverse.

That makes faithfulness *self-certifying*: the net cannot claim a contribution
that doesn't correspond to the real input feature, because the inverse map would
expose it. **Faithfulness verified by reversibility** — that is the new primitive.

## Architecture
For input x ∈ R^n:
- Each feature i passes through a tiny INVERTIBLE 1-D shape function φ_i (strictly
  monotonic -> bijective): g_i = φ_i(x_i).  Invertible => x_i = φ_i^{-1}(g_i).
- Prediction: logit_c = bias_c + Σ_i w_{c,i} · g_i   (exact additive readout).
- Explanation for class c = the contributions {w_{c,i}·g_i}, which SUM to the
  logit exactly AND, via φ^{-1}, reconstruct x exactly.

So the SAME object (the contributions) is (a) the exact explanation and (b) an
invertible code for the input. Faithful + reversible in one representation.

## What we PROVE (each can fail, reported honestly)
1. **Exact faithfulness:** Σ contributions + bias == logit, to ~1e-9, every input.
2. **Reversibility of explanation:** φ^{-1}(g) reconstructs x to ~1e-9.
3. **Self-certifying lie-detection:** perturb an explanation to "lie" -> the
   reverse map no longer reconstructs x -> the lie is caught. Show an opaque
   MLP + SHAP CANNOT do this (its attribution doesn't invert to the input).
4. **Competitive accuracy:** within a small margin of a same-size opaque MLP.
5. **Faithfulness-gap head-to-head:** RFN gap = 0; opaque-MLP+post-hoc gap > 0.

## Honest prior-art framing (filled after corpus scan)
- Invertible nets (NICE/RealNVP), Neural Additive Models, monotonic nets all
  EXIST. The claimed novelty is their FUSION: using invertibility to *certify*
  additive faithfulness — "faithfulness you can verify by reversing." Corpus scan
  result recorded in NOVELTY.md.
