# GatewayNAS — Phase 3 Final Result: Full Search and Final Evaluation of Policy B

*A negative but informative result: Policy B's full search converges to a smaller architecture with lower final accuracy than the official Policy A baseline*

Youssouf Keita — M.Tech Thesis, VLSI Design and Embedded Systems, KIIT University — Supervisor: Dr. Deepak Rout

## 1. Purpose and Scope

This note documents the conclusion of the Phase-3 exploration that began with Finding A.1 of the Algorithm 1-3 audit (evaluation noise) and the ranking-stability result in `GatewayNAS_Phase3_Finding.md` (Policy B outperforming Policy A on ranking stability across three fixed architectures, N=10, real VWW data). This note reports what happened when Policy B was used to drive an actual full Algorithm 3 search end-to-end, and the final trained accuracy of the architecture it confirmed, compared directly against the official baseline (k=7, c=2), 76.14%.

**Headline result:** Policy B's full search confirmed (k=1, c=3) — a much smaller architecture — with a final test accuracy of 65.27%, 10.87 percentage points below the baseline. This is reported as a genuine negative result, together with the methodological journey that produced it and a documented, clearly-labeled hypothesis for why it occurred.

## 2. Recap: The Ranking-Stability Finding That Motivated This Experiment

The earlier Phase-3 measurement compared two evaluation policies for f(k,c) at identical total training cost (3 epochs per candidate): Policy A (official) trains 1 model for 3 sequential epochs, f(k,c) = max validation accuracy; Policy B (candidate) trains 3 independent 1-epoch models (fresh weight init each time), f(k,c) = mean validation accuracy. On 30 real training runs across three FIXED, already-confirmed architectures, Policy B was substantially more stable at ranking those three architectures correctly (full-ranking match 91.0% vs. 55.5%; inversions 3.0% vs. 14.8%; Spearman 0.955 vs. 0.777).

That result measured ranking stability among a small set of KNOWN architectures. It did not test whether Policy B, used to actually DRIVE Algorithm 3's greedy bi-level search (which decides, step by step, whether to keep doubling the number of kernels k), would explore the search space as effectively as Policy A does. This note reports that follow-up experiment.

## 3. A Methodological Correction Before This Result Was Valid

Before this result could be produced, a serious pipeline mismatch was discovered and corrected: the first Policy B search runs (producing since-discarded results (k=1,c=0) and (k=8,c=5)) had used a different, non-stratified data-loading pipeline than the one that actually produced the official (k=7,c=2)/76.14% baseline. The baseline uses a manifest-based stratified split (separate `nas_train`/`nas_validation` manifests for search, `final_train`/`final_validation` for final training) rather than an automatic directory-based split. The Policy B patch was corrected to detect and use this stratified pipeline (`split="nas"`), several stale dataset paths and 11,522 broken symlinks were repaired, and the search was re-run from scratch. All results in this note come from that corrected pipeline; the earlier (k=1,c=0) and (k=8,c=5) results are invalid and are not used for any comparison.

## 4. Step 3 (Corrected): Full Policy B Search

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

## 5. Step 4: Final Training and Test Evaluation

(k=1, c=3) was trained with the exact official final-training protocol, read directly from the real `GatewayNAS.py` source and called unmodified: 100 epochs, batch_size=16, learning_rate=0.01, split="final" (the real final_train/final_validation manifests, 103,706 training / 11,522 validation images). Training wall-clock: 9,500s (2.64h). The resulting quantized model (`resulting_model.tflite`) was then evaluated on the real, held-out `mini_val` test set (8,059 images) via `test_tflite_model` — the same method and same class of test set used to produce the baseline's 76.14% figure — and its RAM/Flash occupancy was measured directly on the actual deployed .tflite file via the real `stm32tflm` binary, with the raw output printed and manually verified (Flash:6184 / Ram:18432, matching the parsed values exactly).

| Metric | (k=1, c=3) — Policy B result | (k=7, c=2) — official baseline | Difference |
|---|---|---|---|
| Test accuracy (mini_val) | 65.27% | 76.14% | −10.87 pp |
| RAM | 18,432 B | 28,672 B | −35.7% |
| Flash | 6,184 B | 9,704 B | −36.3% |
| MACC | 90,422 | 1,404,816 | −93.6% |
| Parameters | 267 | 3,971 | −93.3% |

(k=1, c=3) is dramatically smaller on every hardware dimension — roughly 15x fewer MACC and parameters, about a third less RAM and Flash — but this does not offset a 10.87-percentage-point accuracy drop. The directive from Deepak was to improve performance WITHOUT increasing latency/cost, not to trade accuracy for footprint; by that standard, this result does not constitute an improvement.

## 6. Interpretation: A Documented Hypothesis, Not an Established Fact

The following explanation is a plausible mechanism consistent with the observed trajectory, offered as a hypothesis for future investigation — not a proven cause.

The earlier ranking-stability study (Section 2) tested Policy B's ability to correctly ORDER three already-fixed, already-good architectures. It did not test whether Policy B could correctly guide the sequence of DECISIONS Algorithm 3's greedy outer loop makes — specifically, whether increasing k is worth it. Policy B's three sub-evaluations are always fresh, single-epoch models: a larger, more capable architecture may need more than one epoch to show its true advantage over a smaller one, while a small architecture can reach a locally-reasonable accuracy within a single epoch more easily. If so, Policy B would systematically under-credit larger k relative to Policy A — whose single continuously-trained model, even though also short (3 epochs), lets a larger architecture keep improving across those epochs rather than restarting from scratch three times.

Algorithm 3's structure compounds a single such misjudgment: because the outer loop doubles k only while confirming improvements, one incorrect "k=2 is not better" verdict is enough to collapse the rest of the search — the algorithm never gets to test k=4, 8, or beyond, unlike the official baseline search (Table VI/VII in the paper, and the real baseline log examined for this project), which explored candidates up to k=12 before settling on k=7. This asymmetry — Policy B's ranking-stability advantage among fixed candidates vs. a possible systematic bias against larger candidates when driving the search itself — would explain both the earlier positive finding and this negative one without contradiction.

## 7. Caveats

- This is a single search run (Step 3 v2) and a single final-training run (Step 4) — no repeated trials to quantify variance in either the search outcome or the final accuracy.
- The proposed explanation in Section 6 is not tested here; it would require, for example, comparing Policy A's and Policy B's f(k,c) estimates specifically at k=2 vs. k=1 across several repeated measurements to check whether Policy B's estimate is systematically more pessimistic about larger k.
- Only VWW was tested; this result may or may not generalize to CIFAR-10, Melanoma, or CWRU.
- On-target latency validation (physical NUCLEO board) was not performed for (k=1,c=3) — left as a manual follow-on step if this architecture is pursued further for any other reason.

## 8. Conclusion and Recommendation

The full experimental chain — audit finding, ranking-stability measurement, patch, corrected full search, final training, and test evaluation — was carried through to a definitive, real-hardware answer: for VWW under this protocol, Policy B produces a smaller but substantially less accurate final architecture than the official Policy A baseline. This does not satisfy Deepak's directive to improve performance without increasing latency or cost.

- Report this as a negative result with the documented hypothesis (Section 6) to Deepak, alongside the earlier positive ranking-stability finding — both are genuine, verified findings from the same investigation and belong in the thesis together, not selectively.
- If pursued further, the next experiment suggested by Section 6's hypothesis would be to test whether Policy B systematically under-estimates larger k specifically (not overall ranking accuracy), which the existing measurement scripts (`measure_noise_decomposition_v5.py`) could be adapted to check directly.
- Finding A.2 (seed control) from the original audit remains untested as an alternative lever and has not been ruled out by this result.
