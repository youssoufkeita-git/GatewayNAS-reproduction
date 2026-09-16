# Phase 3 — Evaluation-Policy Investigation for Algorithm 3 (Concluded)

Own-contribution exploration (phase 3 of the thesis trajectory: reproduce →
audit → improve), following from Finding A.1 (evaluation noise) in the
[Algorithm 1-3 audit](../algorithm-audit/). **This investigation is now
concluded with a real-hardware, fully-verified result: negative.**

## Read this first

**[`GatewayNAS_Phase3_Final_Result.docx`](./GatewayNAS_Phase3_Final_Result.docx)**
— the final note. Covers the full journey: the ranking-stability finding that
motivated the experiment, a critical pipeline-correction discovered before
Step 4, the corrected full search, the final training/test result, a
documented (unproven) hypothesis for the negative outcome, and caveats.

The [original ranking-stability note](./GatewayNAS_Phase3_Finding.docx) and
its [summary log](./run_full_N10_summary.log) remain here for context — both
results are genuine and belong in the thesis together, not selectively.

## The question

Does the choice of `f(k,c)` evaluation policy inside Algorithm 3's search
loop affect how reliably it ranks candidate architectures, and does a policy
that ranks better also produce a better *full search*, at identical total
training cost?

- **Policy A** (official): train 1 model for 3 sequential epochs;
  `f(k,c) = max` validation accuracy.
- **Policy B** (candidate): train 3 independent models, 1 epoch each;
  `f(k,c) = mean` validation accuracy.

## Two results, in tension

**Positive** (N=10, three fixed architectures, ranking stability): Policy B
was substantially more stable at ranking three already-known architectures
correctly (full-ranking match 91.0% vs. 55.5%; inversions 3.0% vs. 14.8%).

**Negative** (this note, a real full Algorithm 3 search + full training):
Policy B's search converged to **(k=1, c=3)** — a much smaller architecture
— with **65.27%** final test accuracy, 10.87 points below the official
baseline **(k=7, c=2)**, **76.14%**.

| Metric | (k=1, c=3) — Policy B | (k=7, c=2) — baseline | Difference |
|---|---|---|---|
| Test accuracy | 65.27% | 76.14% | −10.87 pp |
| RAM | 18,432 B | 28,672 B | −35.7% |
| Flash | 6,184 B | 9,704 B | −36.3% |
| MACC | 90,422 | 1,404,816 | −93.6% |
| Parameters | 267 | 3,971 | −93.3% |

(k=1,c=3) is dramatically lighter on every hardware dimension but the
accuracy loss is not offset by that. This does not satisfy the directive to
improve performance **without** increasing latency/cost.

A documented (not proven) hypothesis: the ranking-stability study tested
whether Policy B could correctly *order* fixed architectures — not whether
it could correctly *guide* Algorithm 3's greedy k-doubling search. Policy B's
fresh, single-epoch sub-evaluations may systematically under-credit larger,
more capable architectures that need more than one epoch to show their
advantage, and Algorithm 3's greedy structure means one such misjudgment
(here, k=2 failing to beat k=1) collapses the rest of the search. See the
note for the full argument and caveats.

## Reproducing this result

Scripts are in [`scripts/`](./scripts/):

- `patch_policy_b_evaluation.py` — the Policy B patch (official `GatewayNAS.py`
  is never modified; only `evaluate_architecture_process` is monkey-patched).
  Auto-detects whether the stratified (manifest-based) `GatewayNAS.py` is in
  use and passes `split="nas"` accordingly.
- `step2_reduced_search_policy_b.py` — small integration check before
  committing to a long run.
- `step3_full_search_policy_b_v2.py` — the full search that produced
  (k=1, c=3). **v2** because the first attempt (discarded) ran against the
  wrong, non-stratified data pipeline — see the note, Section 3.
- `step4_train_and_test_resulting_architecture.py` — final 100-epoch
  training + test-set evaluation, calling the official
  `train_resulting_architecture` / `test_tflite_model` methods directly.

**Important:** these scripts require the *stratified* `GatewayNAS.py` (the
one that actually produced the official (k=7,c=2)/76.14% baseline —
manifest-based `nas`/`final` split, not directory-based). That file is not
duplicated in this repo folder; copy it in from where you already keep it
(e.g. `archive/paper_reproduction_manifests/OFFICIAL_RUN/FINAL_RUN_RESULT/GatewayNAS.py`
with its `manifest_dir` path corrected) before running these scripts. See the
note, Section 3, for exactly what was wrong and how it was fixed.

Summary logs (cleaned, not the raw multi-thousand-line originals):
[`step3_v2_summary.log`](./step3_v2_summary.log) (search trajectory, all
cross-checks),
[`step4_summary.log`](./step4_summary.log) (training, test accuracy,
RAM/Flash).

## Status

Concluded. Report both results (positive ranking-stability, negative
full-search) to Deepak together. If pursued further, the next experiment
suggested by the documented hypothesis is to test whether Policy B
specifically under-estimates larger k (not overall ranking accuracy) —
`measure_noise_decomposition_v5.py` in
[`../algorithm-audit/scripts/`](../algorithm-audit/scripts/) could be
adapted for this. Finding A.2 (seed control) from the original audit remains
an untested alternative lever.
