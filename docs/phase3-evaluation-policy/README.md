# Phase 3 — Evaluation-Policy Investigation for Algorithm 3 (Concluded)

Own-contribution exploration (phase 3 of the thesis trajectory: reproduce →
audit → improve), following from Finding A.1 (evaluation noise) in the
[Algorithm 1-3 audit](../algorithm-audit/). **This investigation is now
concluded with a single, internally consistent, real-hardware-verified
result: negative.**

## Read this first

**[`GatewayNAS_Phase3_Final_Result.md`](./GatewayNAS_Phase3_Final_Result.md)**
— the final note (renders directly on GitHub), and the single authoritative
source for this investigation's conclusion. Covers: the original
ranking-stability measurement, the pipeline-mismatch discovery, the
corrected ranking-stability re-measurement (which reverses the original
result), the full search, the final training/test result, and a single
coherent explanation consistent with all of it.

`GatewayNAS_Phase3_Finding.md` is the original, now-superseded intermediate
note — kept for the historical record and methodology only. It carries a
prominent notice pointing here; its own numbers are not valid.

Word copies of both notes (`.docx`) are also included for offline
reading/editing — same content as the `.md` files.

## The question

Does the choice of `f(k,c)` evaluation policy inside Algorithm 3's search
loop affect how reliably it ranks candidate architectures, and does a policy
that ranks better also produce a better *full search*, at identical total
training cost?

- **Policy A** (official): train 1 model for 3 sequential epochs;
  `f(k,c) = max` validation accuracy.
- **Policy B** (candidate): train 3 independent models, 1 epoch each;
  `f(k,c) = mean` validation accuracy.

## One consolidated negative result

Once measured on the real, stratified data pipeline the actual search uses
(a 10% subset of the training data, not the full set — see the note,
Section 3, for how this was discovered), all three real-hardware
measurements agree: **Policy B underperforms Policy A.**

| | Ranking stability (corrected) | Full search | Final trained accuracy |
|---|---|---|---|
| Policy A / baseline | 64.8% full-ranking match, Spearman 0.824 | (k=7, c=2) | **76.14%** |
| Policy B | 48.1% full-ranking match, Spearman 0.705 | (k=1, c=3) | **65.27%** |

(k=1, c=3) is dramatically lighter on every hardware dimension (RAM −35.7%,
Flash −36.3%, MACC −93.6%, params −93.3%) but the accuracy loss (−10.87 pp)
is not offset by that. This does not satisfy the directive to improve
performance **without** increasing latency/cost.

**Why:** Policy B's design assumes run-to-run noise (weight init, data
shuffling) dominates epoch-to-epoch learning variation, so averaging three
independent single-epoch runs cancels more noise than it costs in forgone
convergence. This held on the full 115k-image dataset (the original,
wrong-pipeline measurement) but does **not** hold for 2 of 3 architectures on
the real ~11.5k-image NAS subset the search actually uses — with an order of
magnitude less data per epoch, epoch-to-epoch variation becomes comparable to
or larger than run-to-run noise, so Policy B's averaging no longer buys the
stability it was designed for while still paying its full convergence cost.
See the note, Section 7, for the full argument.

## Reproducing this result

Scripts are in [`scripts/`](./scripts/):

- `patch_policy_b_evaluation.py` — the Policy B patch for the search
  (official `GatewayNAS.py` is never modified; only
  `evaluate_architecture_process` is monkey-patched). Auto-detects the
  stratified pipeline and passes `split="nas"` accordingly.
- `measure_noise_decomposition_v5.py` — the ranking-stability measurement
  protocol, with the same split-detection fix applied. Used for both the
  original (wrong-pipeline) and corrected re-measurement.
- `run_real_experiment.py` — driver for the ranking-stability measurement
  (three fixed architectures, N=10 independent runs each).
- `step2_reduced_search_policy_b.py` — small integration check before
  committing to a long search run.
- `step3_full_search_policy_b_v2.py` — the full search that produced
  (k=1, c=3). **v2** because the first attempt (discarded) ran against the
  wrong, non-stratified data pipeline.
- `step4_train_and_test_resulting_architecture.py` — final 100-epoch
  training + test-set evaluation, calling the official
  `train_resulting_architecture` / `test_tflite_model` methods directly.
- `GatewayNAS.py` — the real, stratified (manifest-based) version that
  actually produced the (k=7,c=2)/76.14% baseline, with its `manifest_dir`
  path corrected to this machine's real location. This is NOT the plain
  official file from the audit folder.

Summary logs (cleaned, not the raw multi-thousand-line originals):
[`run_full_N10_summary.log`](./run_full_N10_summary.log) (original,
wrong-pipeline ranking-stability measurement),
[`run_full_N10_stratified_summary.log`](./run_full_N10_stratified_summary.log)
(corrected re-measurement), [`step3_v2_summary.log`](./step3_v2_summary.log)
(search trajectory, all cross-checks), [`step4_summary.log`](./step4_summary.log)
(training, test accuracy, RAM/Flash).

## Seed control (Finding A.2)

**[`A2_Seed_Control_Note.md`](./A2_Seed_Control_Note.md)** - does fixing the
seed make the evaluation of a candidate more reliable? Same architecture
(k=7, c=2), same stratified NAS subset and same `GatewayNAS.py` as above.
A fixed seed makes one evaluation fully repeatable, but changing the seed
value moves the score by about as much as the unseeded run-to-run spread, so
seed control does not make the search's comparisons more reliable. Scripts:
`scripts/a2_step2_unseeded_baseline.py`, `scripts/a2_step2b_seed_hypothesis_test.py`,
`scripts/a2_step2c_seed_choice_variance.py`; log excerpts
`a2_step2_summary.log`, `a2_step2b_summary.log`, `a2_step2c_summary.log`.

## Status

Concluded. Single, internally consistent negative result — report it as such,
not as two findings in tension. Finding A.2 (seed control) from the original
audit was tested afterwards (19 September 2026) and does not help either: see
[`A2_Seed_Control_Note.md`](./A2_Seed_Control_Note.md). The pipeline-mismatch discovery
itself is a reportable methodological finding in its own right (see the
note, Section 3).
