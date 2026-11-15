# GatewayNAS — Phase 3 Final Result: Full Search, Final Evaluation, and Corrected Ranking-Stability Re-Measurement

*A single, coherent negative result: once measured on the same data pipeline the real search actually uses, Policy B is worse than the official Policy A on every measure — ranking stability, full search outcome, and final trained accuracy*

Youssouf Keita — M.Tech Thesis, VLSI Design and Embedded Systems, KIIT University — Supervisor: Dr. Deepak Rout

## 1. Purpose and Scope

This note documents the conclusion of the Phase-3 exploration that began with Finding A.1 of the Algorithm 1-3 audit (evaluation noise). It supersedes the ranking-stability numbers originally reported in `GatewayNAS_Phase3_Finding.md` — those were measured on the wrong data pipeline (Section 3) and are corrected here (Section 4). With the correction in place, there is no longer any tension between a "positive" ranking-stability result and a "negative" full-search result: **all three real-hardware measurements now agree**. Policy B is less reliable at ranking architectures, produces a worse full search, and trains to a lower final accuracy than the official Policy A, once everything is measured on the actual data the real search uses.

**Headline result:** Policy B's full search confirmed (k=1, c=3) — a much smaller architecture — with a final test accuracy of 65.27%, 10.87 percentage points below the baseline (k=7, c=2), 76.14%. The corrected ranking-stability re-measurement shows Policy A outperforming Policy B on every metric (full-ranking match 64.8% vs. 48.1%; Spearman 0.824 vs. 0.705), the reverse of what the original, wrong-pipeline measurement had shown.

## 2. Recap: The Original Ranking-Stability Finding (Later Found to Be on the Wrong Pipeline)

The original Phase-3 measurement compared two evaluation policies for f(k,c) at identical total training cost (3 epochs per candidate): Policy A (official) trains 1 model for 3 sequential epochs, f(k,c) = max validation accuracy; Policy B (candidate) trains 3 independent 1-epoch models (fresh weight init each time), f(k,c) = mean validation accuracy. On 30 real training runs across three FIXED architectures (A_small=(1,1), B_medium=(4,4), C_large=(7,2)), Policy B appeared substantially more stable at ranking those three architectures correctly (full-ranking match 91.0% vs. 55.5%; inversions 3.0% vs. 14.8%; Spearman 0.955 vs. 0.777).

That measurement was run with `run_real_experiment.py` against the full VWW training set (`maxi_train`, 115,228 images) — before the stratified, manifest-based data pipeline (the one that actually produces every official search result, including the (k=7,c=2) baseline) had been discovered. Algorithm 3's real search evaluates candidates against a 10% subset of the training data (`nas_10pct`, ~11,522 images), not the full set. **This original ranking-stability result is therefore not measured on the same data the real search uses, and is superseded by Section 4 below.**

## 3. The Pipeline-Mismatch Discovery

Before Step 4 (final training) could be run, a serious pipeline mismatch was discovered and corrected: the first Policy B search runs (producing since-discarded results (k=1,c=0) and (k=8,c=5)) had used a different, non-stratified data-loading pipeline than the one that actually produced the official (k=7,c=2)/76.14% baseline. The baseline uses a manifest-based stratified split (separate `nas_train`/`nas_validation` manifests, drawn from the 10% NAS subset, for search; `final_train`/`final_validation`, drawn from the full training set, for final training) rather than an automatic directory-based split. The Policy B patch was corrected to detect and use this stratified pipeline (`split="nas"`), several stale dataset paths and 11,522 broken symlinks were repaired, and the search (Section 5) was re-run from scratch on the corrected pipeline. Once this was fixed, it became clear the original ranking-stability measurement (Section 2) needed the same correction — it had been run before the fix existed, using a `GatewayNAS.py` that did not yet support the `split` parameter at all, silently defaulting to the full training set rather than the 10% NAS subset.

## 4. Corrected Ranking-Stability Re-Measurement

`measure_noise_decomposition_v5.py` was updated with the identical fix applied to the search patch: it now detects whether `load_training_and_validation_sets` accepts a `split` parameter and passes `split="nas"` when it does (verified via signature inspection, not a bare try/except, so a real error is never silently swallowed). The same three architectures, the same 10 independent runs each, the same 2,000-bootstrap ranking-stability protocol as the original measurement (Section 2) were re-run — this time against the real 10% NAS subset (8,066 training / 3,456 validation images). 30 models, 0 failures, 893.6s (14.9 min) wall-clock — markedly faster than the original 8,993.8s (149.9 min), consistent with training on roughly a tenth of the data per epoch.

| Architecture | Dispersion ratio — WRONG pipeline (full dataset) | Dispersion ratio — CORRECTED pipeline (10% NAS subset) |
|---|---|---|
| A_small (1,1) | 1.68 | 1.91 |
| B_medium (4,4) | 1.63 | 0.79 |
| C_large (7,2) | 1.32 | 0.58 |

On the full dataset, all three architectures showed between-run dispersion exceeding within-run (epoch-to-epoch) dispersion — the premise that motivated Policy B (averaging across independent runs cancels the dominant noise source). On the real 10% NAS subset, this premise only still holds for the smallest architecture; for the two larger ones, within-run dispersion is now comparable to or exceeds between-run dispersion. With less training data per epoch, epoch-to-epoch learning progress becomes a proportionally larger source of variation in f(k,c) than run-to-run initialization noise — undermining the core assumption behind Policy B's design.

| Ranking metric (2000 bootstrap resamples) | Policy A — WRONG pipeline | Policy B — WRONG pipeline | Policy A — CORRECTED pipeline | Policy B — CORRECTED pipeline |
|---|---|---|---|---|
| Full-ranking exact match rate | 55.5% | 91.0% | **64.8%** | 48.1% |
| Concordant pairs | 85.2% | 97.0% | **88.3%** | 81.4% |
| Discordant pairs (inversions) | 14.8% | 3.0% | 11.7% | **18.5%** |
| Mean Spearman rank correlation | 0.777 | 0.955 | **0.824** | 0.705 |

Once measured on the correct pipeline, Policy A outperforms Policy B on every ranking metric — the reverse of the original, wrong-pipeline result. This is now consistent with the full-search outcome in Section 5: Policy B is not simply less reliable at guiding a greedy search while still being a good ranker of fixed candidates (the earlier, more complex hypothesis) — it is a worse estimator than Policy A outright, under the data conditions the real search actually operates in.

## 5. Step 3 (Corrected): Full Policy B Search

Ran against the corrected stratified pipeline, real RAM/Flash/MACC constraints unchanged (40960/131072/2740000), budget re-derived from real measurements under this pipeline (~1h25 estimated, 3h allocated as a safety margin). The search finished naturally in 20 minutes (1191.9s).

| Verification signal | Result |
|---|---|
| Candidates Algorithm 2 kept in S_alpha | 60/61 — exact match to the real official baseline run's coverage |
| Candidates evaluated by Policy B | 12, all with complete 3-run + 1-mean logging |
| Timeout vs. natural exhaustion | Natural exhaustion confirmed (no resource-depletion message) |
| Stratified pipeline confirmed active | Yes, throughout (manifest-based `split="nas"` logging present on every candidate) |

Search trajectory, reconstructed from the log and cross-validated against the evaluated-candidate count (6+6=12, matching exactly):

| k tested | c range | Best result at this k | Outcome |
|---|---|---|---|
| 1 | 0-5 | c=3, f=0.592 | Confirmed (starting point) |
| 2 | 0-5 | c=3, f=0.582 | Not confirmed — did not beat 0.592 |

Because k=2 failed to improve on k=1's result, the step-size reduction immediately drove the next proposed k-bar back to the already-confirmed k=1, so the search terminated at (k=1, c=3) without exploring k=4, 8, or beyond.

## 6. Step 4: Final Training and Test Evaluation

(k=1, c=3) was trained with the exact official final-training protocol, read directly from the real `GatewayNAS.py` source and called unmodified: 100 epochs, batch_size=16, learning_rate=0.01, split="final" (the real final_train/final_validation manifests, 103,706 training / 11,522 validation images). Training wall-clock: 9,500s (2.64h). The resulting quantized model (`resulting_model.tflite`) was then evaluated on the real, held-out `mini_val` test set (8,059 images) via `test_tflite_model` — the same method and same class of test set used to produce the baseline's 76.14% figure — and its RAM/Flash occupancy was measured directly on the actual deployed .tflite file via the real `stm32tflm` binary, with the raw output printed and manually verified (Flash:6184 / Ram:18432, matching the parsed values exactly).

| Metric | (k=1, c=3) — Policy B result | (k=7, c=2) — official baseline | Difference |
|---|---|---|---|
| Test accuracy (mini_val) | 65.27% | 76.14% | −10.87 pp |
| RAM | 18,432 B | 28,672 B | −35.7% |
| Flash | 6,184 B | 9,704 B | −36.3% |
| MACC | 90,422 | 1,404,816 | −93.6% |
| Parameters | 267 | 3,971 | −93.3% |

(k=1, c=3) is dramatically smaller on every hardware dimension — roughly 15x fewer MACC and parameters, about a third less RAM and Flash — but this does not offset a 10.87-percentage-point accuracy drop. The directive from Deepak was to improve performance WITHOUT increasing latency/cost, not to trade accuracy for footprint; by that standard, this result does not constitute an improvement.

## 7. Interpretation: A Single Coherent Explanation

With the ranking-stability measurement corrected (Section 4), the explanation for Policy B's underperformance is simpler than originally hypothesized, and is now supported by all three real-hardware measurements rather than requiring a separate mechanism for each:

Policy B's design rests on one assumption — that run-to-run noise (weight initialization, data shuffling) dominates epoch-to-epoch learning variation, so averaging three independent single-epoch runs cancels more noise than it costs in forgone convergence. This assumption was confirmed on the full 115k-image dataset (Section 2's original measurement) but does **not** hold for two of the three architectures on the real 11.5k-image NAS subset the search actually uses (Section 4): with an order of magnitude less data per epoch, epoch-to-epoch learning progress becomes a comparable or larger source of variation than run-to-run noise. Policy B's averaging therefore no longer buys the stability it was designed for, while it still pays the full cost of never reaching more than one epoch of convergence per sub-run. This single mechanism is consistent with Policy B underperforming at ranking fixed architectures (Section 4), at guiding Algorithm 3's greedy search (Section 5 — one early misjudgment at k=2 collapsed the rest of the search), and at the resulting architecture's final trained accuracy (Section 6).

## 8. Caveats

- The corrected ranking-stability re-measurement (Section 4) and the full search (Section 5) are each a single set of runs (10 runs x 3 architectures for the former, one search for the latter) — no repeated trials to quantify run-to-run variance in the search outcome itself.
- Only VWW was tested; this result may or may not generalize to CIFAR-10, Melanoma, or CWRU, and the specific finding that within-run dispersion becomes comparable to between-run dispersion on the 10% subset may be dataset- or subset-size-specific.
- On-target latency validation (physical NUCLEO board) was not performed for (k=1,c=3) — left as a manual follow-on step if this architecture is pursued further for any other reason.

## 9. Conclusion and Recommendation

The full experimental chain — audit finding, initial (later corrected) ranking-stability measurement, patch, corrected full search, final training, test evaluation, and corrected ranking-stability re-measurement — now converges on one consistent, real-hardware-verified answer: for VWW under this protocol, Policy B underperforms the official Policy A on every measure once evaluated on the same data pipeline the real search uses. This does not satisfy Deepak's directive to improve performance without increasing latency or cost.

- Report this as a single, internally consistent negative result — the original positive ranking-stability finding does not survive the pipeline correction and should not be presented alongside this result as an open tension; it is superseded.
- Finding A.2 (seed control) from the original audit remains untested as an alternative lever and has not been ruled out by this result.
  *Update, 19 September 2026: A.2 was tested after this note and does not help; see [`A2_Seed_Control_Note.md`](./A2_Seed_Control_Note.md).*
- The pipeline-mismatch discovery itself (Section 3) is a genuine, reportable methodological finding in its own right: it affected both the search and, as this note documents, the evaluation-policy measurement that motivated it — a caution for any future Phase-3-style experiment on this codebase to verify against the real, stratified pipeline from the start.
