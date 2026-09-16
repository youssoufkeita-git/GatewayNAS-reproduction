# Phase 3 — Evaluation-Policy Finding for Algorithm 3

Own-contribution exploration (phase 3 of the thesis trajectory: reproduce →
audit → improve), following directly from Finding A.1 (evaluation noise) in
the [Algorithm 1-3 audit](../algorithm-audit/). This is a real-hardware
measurement, not yet a patch to the official `GatewayNAS.py`.

## Read this first

**[`GatewayNAS_Phase3_Finding.docx`](./GatewayNAS_Phase3_Finding.docx)** —
the full note: methodology, the N=2 pipeline-check trial (reported as a
cautionary small-sample contrast, not evidence), the real N=10 result,
mechanism explanation, caveats, and next steps.

## The question

Does the choice of `f(k,c)` evaluation policy inside Algorithm 3's search
loop affect how reliably it ranks candidate architectures — at **identical
total training cost**?

- **Policy A** (official): train 1 model for 3 sequential epochs;
  `f(k,c) = max` validation accuracy across those epochs.
- **Policy B** (candidate): train 3 independent models, 1 epoch each (fresh
  weight init each time); `f(k,c) = mean` validation accuracy across those
  3 single-epoch runs.

Neither policy touches the deployed model's RAM, Flash, MACC, or latency —
those depend only on the confirmed `(k,c)`, never on how `f(k,c)` was
estimated during search.

## Headline result

30 models trained on real VWW data (3 architectures × 10 independent runs ×
3 epochs, 0 failures, ~2.5 h wall-clock). Ranking-stability metrics
(bootstrap, 2,000 resamples, conditional on these 10 runs per architecture):

| Metric | Policy A (max) | Policy B (mean) |
|---|---|---|
| Full-ranking exact match rate | 55.5% | **91.0%** |
| Concordant pairs | 85.2% | **97.0%** |
| Discordant pairs (inversions) | 14.8% | **3.0%** |
| Mean Spearman rank correlation | 0.777 | **0.955** |

Policy B keeps a lower raw mean (order-statistic bias + convergence
advantage favor Policy A, as expected) but is **substantially more stable**
at ranking architectures correctly — the property Algorithm 3 actually
needs, since it only ever makes relative comparisons between candidates.

A smaller N=2 trial, run first to check the pipeline, showed the *opposite*
result (51.8%/12.6% favoring Policy A) — a small-sample artifact: variance
estimated from 2 points is itself unreliable. The full N=10 run was
specifically needed to resolve this before drawing any conclusion. Both
are documented in the note for that reason.

## Reproducing the measurement

The scripts live in
[`../algorithm-audit/scripts/`](../algorithm-audit/scripts/):
`measure_noise_decomposition_v5.py` (protocol) and `run_real_experiment.py`
(driver, already configured with the real VWW dataset path and the three
architectures used here). Set `N_RUNS = 10` in
`measure_noise_decomposition_v5.py` and run:

```bash
conda activate gatewaynas
cd docs/algorithm-audit/scripts/
python3 run_real_experiment.py
```

Expect ~2.5 hours wall-clock on CPU. The full raw log (including per-epoch
Keras progress output) is not included here; a cleaned summary — final
per-run accuracies and the summary tables — is at
[`run_full_N10_summary.log`](./run_full_N10_summary.log).

## Status and next steps

Promising candidate for the thesis's own contribution, not yet a validated
patch. Remaining caveats (conditional bootstrap, three architectures from
heterogeneous original search protocols, single dataset) are detailed in
the note. Next:

1. Write and test the actual code change to `evaluate_architecture_process`
   as a documented deviation from the official baseline.
2. Run a full Algorithm 3 search on VWW with Policy B in place of Policy A,
   and compare the final confirmed `(k,c)` and its full-training test
   accuracy against the existing Policy-A baseline `(7,2)`, 76.5%.
3. If time allows, repeat the measurement on another dataset (CIFAR-10 or
   Melanoma) to check generalization.
