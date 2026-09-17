# GatewayNAS — Phase 3 Finding: Evaluation-Policy Comparison for Algorithm 3

*Policy A (official: 1 model, N sequential epochs, max) vs. Policy B (proposed: N independent 1-epoch models, mean) — real-hardware results on Visual Wake Words*

Youssouf Keita — M.Tech Thesis, VLSI Design and Embedded Systems, KIIT University — Supervisor: Dr. Deepak Rout

> **⚠️ SUPERSEDED — read `GatewayNAS_Phase3_Final_Result.md` instead.**
> The measurement in this note was run against the full VWW training set
> (`maxi_train`, 115,228 images) before the stratified, manifest-based data
> pipeline that the real Algorithm 3 search actually uses (a 10% subset,
> `nas_10pct`, ~11,522 images) had been discovered. Once corrected and
> re-measured on the real pipeline, the result **reverses**: Policy A
> outperforms Policy B on every ranking metric, not the other way around.
> This note is kept for the historical record and methodology only — its
> numbers and conclusion below are not valid. See `GatewayNAS_Phase3_Final_Result.md`,
> Sections 2–4, for the full correction and the corrected numbers.

## 1. Purpose and Scope

This note documents a Phase-3 (own-contribution) exploration following the Algorithm 1-3 audit: whether the choice of f(k,c) evaluation policy used inside Algorithm 3's search loop affects the ranking stability of candidate architectures, at identical total training cost. This is not yet a proposal to patch the official GatewayNAS.py — it is a real-hardware measurement intended to establish whether the idea is worth pursuing further, following Deepak's directive to look for performance improvements that do not increase latency or cost.

Two evaluation policies for f(k,c) are compared, both costing exactly N training epochs per candidate architecture (N=3 here, matching the official `epochs_to_evaluate`):

- **Policy A** (official): train one model for N sequential epochs; f(k,c) = max validation accuracy observed across those N epochs.
- **Policy B** (candidate): train N independent models, one epoch each (fresh weight initialization every time); f(k,c) = mean validation accuracy across those N single-epoch runs.

Neither policy changes the deployed model's RAM, Flash, MACC, or latency — those depend only on the confirmed (k,c), never on how f(k,c) was estimated during search.

## 2. Methodology

- Three real, JSON-artifact-confirmed architectures from the VWW reproduction were used: A_small=(1,1), B_medium=(4,4), C_large=(7,2). These originate from non-identical original search protocols (see provenance note below) but were re-measured here under one uniform protocol.
- For each architecture, 10 independent training runs of 3 epochs each were executed on the real VWW dataset (115,228 images, person/notperson), using the exact quantization and compile sequence of the official `evaluate_architecture_process`.
- Policy A and Policy B were then evaluated by bootstrap resampling of these 10 real runs per architecture (2,000 resamples), comparing each policy's induced ranking of the three architectures against a reference ranking built from the pooled epoch-3 mean.
- Metrics: full-ranking exact match rate; pairwise concordance/discordance (inversion) rate; tie-aware Spearman rank correlation — chosen because Algorithm 3 only ever makes relative comparisons between candidates, never judges one against an absolute ground truth.
- A smaller N=2 trial was run first (to verify the pipeline before committing ~2.5 hours of real training) and is reported alongside the N=10 result specifically because it illustrates a small-sample pitfall relevant to interpreting the final result.

## 3. Provenance and a Methodological Caveat

A_small comes from `results/run3_stratified_epochs3/resulting_architecture.json` (stratified split, 3 epochs); B_medium from `results/run4_stratified_epochs50/resulting_architecture.json` (stratified split, 50 epochs); C_large from `models/VWW/resulting_architecture.json` (the official documented VWW result, 76.5% dataset accuracy). These three were originally found under different search protocols and are not presented as a controlled small/medium/large comparison from a single run.

A separate and more important caveat applies to the ranking-stability numbers themselves: the reference ranking and both policies are computed from the SAME 10 collected traces per architecture (Policy A's max directly reuses the same epoch-3 values that define the reference). Every percentage below is a bootstrap estimate of stability CONDITIONAL on this one set of real measurements, not an independent validation on a held-out set of runs.

## 4. Preliminary N=2 Trial (Pipeline Check — Not Decision-Relevant)

Before committing to the full run, a reduced N=2 trial (2 runs per architecture instead of 10) was executed to confirm the pipeline worked end-to-end on real hardware. Its result is reported here specifically as a cautionary contrast with Section 5, not as evidence: variance estimated from only 2 points is itself highly unreliable.

| Architecture | Between-run / within-run dispersion ratio (N=2) | Policy A mean (std) | Policy B mean (std of mean) |
|---|---|---|---|
| A_small (1,1) | 0.01 | 0.6147 (0.0084) | 0.5731 (0.0014) |
| B_medium (4,4) | 0.66 | 0.6826 (0.0118) | 0.6411 (0.0115) |
| C_large (7,2) | 0.00 | 0.6844 (0.0057) | 0.6354 (0.0007) |

| Ranking metric (N=2, 2000 bootstrap resamples) | Policy A (max) | Policy B (mean) |
|---|---|---|
| Full-ranking exact match rate | 51.8% | 12.6% |
| Concordant pairs | 83.9% | 70.8% |
| Discordant pairs (inversions) | 16.1% | 29.1% |
| Mean Spearman rank correlation | 0.759 | 0.563 |

At N=2, Policy A appears clearly better. Taken at face value this would have closed the investigation. It was not taken at face value, for exactly the reason the dispersion ratios show: a ratio near 0 computed from 2 points is not evidence that between-run variance is genuinely small — it is consistent with the sampling noise of a 2-point variance estimate, which has very high variance itself. The full N=10 run was run specifically to resolve this before drawing any conclusion.

## 5. Real N=10 Result (Decision-Relevant)

30 models were trained on real VWW data (10 independent runs × 3 epochs × 3 architectures), 0 failures, 8993.8 s (149.9 min) wall-clock.

| Architecture | Between-run / within-run dispersion ratio (N=10) | Policy A mean (std) | Policy B mean (std of mean) |
|---|---|---|---|
| A_small (1,1) | 1.68 | 0.5987 (0.0103) | 0.5767 (0.0108) |
| B_medium (4,4) | 1.63 | 0.6887 (0.0163) | 0.6620 (0.0109) |
| C_large (7,2) | 1.32 | 0.6877 (0.0123) | 0.6233 (0.0239) |

At N=10, every dispersion ratio is above 1: between-run variance now genuinely exceeds within-run variance for all three architectures, the opposite of what the N=2 trial suggested. This is the more reliable estimate — variance computed from 10 points is far less susceptible to the small-sample distortion seen in Section 4 — and it directly confirms the hypothesis motivating Policy B: run-to-run noise (weight initialization, data shuffling) is the dominant noise source in `evaluate_architecture_process`, not epoch-to-epoch drift within one run.

| Ranking metric (N=10, 2000 bootstrap resamples) | Policy A (max) | Policy B (mean) |
|---|---|---|
| Full-ranking exact match rate | 55.5% | **91.0%** |
| Concordant pairs | 85.2% | **97.0%** |
| Discordant pairs (inversions) | 14.8% | **3.0%** |
| Mean Spearman rank correlation | 0.777 | **0.955** |

Reference ranking (pooled epoch-3 mean): A_small, C_large, B_medium. On every ranking metric, Policy B substantially outperforms Policy A — full-ranking accuracy nearly doubles (55.5% to 91.0%), and inversions drop by roughly a factor of five (14.8% to 3.0%).

## 6. Why This Happens: The Mechanism

Policy A keeps a higher raw mean in every architecture (e.g. B_medium: 0.6887 vs. 0.6620) — expected, since it benefits from an order-statistic bias (the max of 3 correlated draws exceeds a single draw's expectation) and from genuine cumulative learning across 3 epochs of one model, which Policy B's independent single-epoch models never reach.

But Policy A pays for that higher mean with much greater instability: because it is a single sample (the max of one run's 3 epochs), an unlucky whole-run realization — one bad weight initialization or data shuffle — can shift its value enough to flip a close ranking between two architectures. Policy B, being an average of 3 independent runs, cancels out a substantial share of exactly that dominant between-run noise source, at the cost of never reaching full 3-epoch convergence. On real VWW data, the stability gained from averaging clearly outweighs the convergence given up, for the purpose Algorithm 3 actually needs: getting the RELATIVE ranking right, not the absolute accuracy level.

## 7. Remaining Caveats

- Conditional bootstrap, not independent validation: the reference ranking and both policies are built from the same 10 real runs per architecture. A true independent check would require a further held-out set of runs not used to build the reference.
- Three architectures only, from heterogeneous original search protocols (Section 3) — re-measured here under one uniform protocol, but the underlying search-space landscape they represent is not a controlled small/medium/large sweep from a single run.
- Single dataset (VWW): this result has not yet been checked on CIFAR-10, Melanoma, or CWRU.
- This measures ranking stability among three fixed, already-known-good architectures — it does not yet show that a full Algorithm 3 search using Policy B would discover a genuinely different, better final architecture than the one Policy A already found ((7,2), 76.5% dataset accuracy). **See `GatewayNAS_Phase3_Final_Result.md` for that follow-up experiment and its outcome.**

## 8. Conclusion and Next Steps (as understood at the time this note was written)

The real-hardware evidence is substantially stronger than the exploratory simulations that motivated it: on 30 real training runs, Policy B is a more stable ranking signal than the official Policy A, across every metric measured, at identical total training cost. This was, at this point in the investigation, a genuinely promising candidate for the thesis's own contribution (phase 3), not yet a validated patch.

- Write and test the actual code change to `evaluate_architecture_process` (train N independent 1-epoch models, average) as a documented deviation from the official baseline, per the project's established baseline-vs-contribution separation.
- Run a full Algorithm 3 search on VWW with Policy B in place of Policy A, and compare the final confirmed (k,c) and its full-training test accuracy against the existing Policy-A baseline (7,2), 76.5%.
- If time allows, repeat the ranking-stability measurement (Sections 4-5's protocol) on at least one more dataset (CIFAR-10 or Melanoma) to check whether the between-run-dominates-within-run pattern found here on VWW generalizes.
- Share this note with Deepak alongside the Algorithm 1-3 audit note, since this finding builds directly on Finding A.1 (evaluation noise) identified there.

**Outcome of the first two bullets above, and of the pipeline correction that invalidated this note's own ranking-stability numbers: see `GatewayNAS_Phase3_Final_Result.md`, the single authoritative source for this investigation's conclusion.**
