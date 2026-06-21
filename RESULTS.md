# Reversible Faithful Net (RFN) — Results

**Date:** 2026-06-15 · **Verdict:** DEMONSTRATED ✅ (mechanism, honest scope)

## What it is
A tiny net (43 params) that connects all four "small/sharp/doesn't-deceive"
threads into one object: faithful-by-construction + reversible + self-certifying
+ measurably better-than-opaque on the faithfulness gap.

## Measured results (results/rfn_results.json)
| Property | RFN | Opaque MLP |
|---|---|---|
| params | **43** | 75 |
| test accuracy | **0.924** | 0.920 |
| faithfulness gap (explanation vs computation) | **1.78e-15** | **6.72** |
| explanation reconstructs input | **1.33e-15** | — (no inverse) |
| lie caught by reverse pass | **YES (mismatch 1.544)** | impossible by construction |

## The core idea (why it "cannot lie")
The explanation = per-feature contributions that (a) SUM to the logit exactly,
and (b) INVERT to the exact input via monotonic (bijective) shape functions.
So a false explanation is caught: edit a contribution to overstate a feature,
and the inverse map no longer reconstructs the real input. **Reversibility is the
integrity certificate on faithfulness.** An opaque MLP + post-hoc attribution has
no inverse, so a lie there is undetectable in principle (gap 6.72 = the lie room).

## The honest engineering note
First run FAILED property [2] (recon error 500) — a bisection bug in the inverse
(conflicting bound updates) saturated at the search limit, which also made
lie-detection trivially "pass" for the wrong reason. Fixed the bisection;
recon error dropped to 1.3e-15 and lie-detection became a meaningful 1.544. The
PASS is real, post-fix; the failure is documented so the result is trustworthy.

## Novelty (see NOVELTY.md — checked vs 701k papers + live web)
Invertible nets, NAMs, self-attributing models all EXIST. The unoccupied cell is
their fusion: **invertibility used as a tamper-check that catches a forged
attribution.** Claim stated as "not found", not "provably first."

## Honest limits
- Tiny tabular task, monotone-additive structure (RFN's inductive bias fits it).
  On data with strong feature INTERACTIONS, pure-additive RFN will lose accuracy
  — interaction terms would need careful design to stay invertible (open work).
- "Cannot lie" = cannot misrepresent per-feature contribution without failing
  input reconstruction. It is NOT a claim about higher-level semantic honesty.
- Mechanism demo, not a trained large model. Scales to more features trivially;
  scaling the *guarantee* to deep/interacting nets is the real next problem.

## Relation to the other test-folder work
- Reuses the **reversibility** primitive from `../reversible-reasoning` — here it
  certifies *faithfulness* instead of compressing *traces*. Same core idea, new use.
- Directly answers the Mythos "unfaithful/illegible reasoning" problem from
  `thiuie/reports/05,07`: RFN is the constructive opposite — a model whose stated
  reasons are provably its real reasons.
