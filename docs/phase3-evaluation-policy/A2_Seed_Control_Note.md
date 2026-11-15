# Finding A.2 (Seed Control): Does Fixing the Seed Make Algorithm 3's Evaluation More Reliable?

Follow-up to Finding A.2 of the [Algorithm 1-3 audit](../algorithm-audit/) and to the Policy B investigation in this folder. Runs of 19 September 2026, VWW, CPU workstation (WSL2).

## The question

Algorithm 3 scores each candidate architecture once: one model, 3 sequential epochs, `f(k,c)` = maximum validation accuracy (`evaluate_architecture_process`). No global seed is set, so the same candidate gives a different score each time it is evaluated (Finding A.2). Would fixing the seed remove this uncertainty from the search's comparisons?

## Setup (common to the three steps)

- Architecture (k=7, c=2), the VWW baseline of this folder ("C_large" in the ranking-stability study).
- Evaluation protocol of the official `evaluate_architecture_process`, unchanged: 3 epochs, maximum validation accuracy.
- Data: the stratified NAS subset of VWW used by the real search (8,066 training images, 3,456 validation images), loaded through the stratified `GatewayNAS.py` of [`scripts/`](./scripts/) with `split="nas"`. That file prints the `NAS STRATIFIED DATASET` banner seen in the logs. The docstrings of Steps 2b and 2c call it "the official, unmodified GatewayNAS.py"; it is the official code plus this project's stratified-split patch, not the plain official file of `../algorithm-audit/scripts/`.
- Seeds, when used, are set from the driver script (`random.seed`, `np.random.seed`, `tf.random.set_seed`) immediately before each run. `GatewayNAS.py` itself is not modified.

## Results

| Step | Condition | Runs | max validation accuracy |
|---|---|---|---|
| 2 | no seed | 10 | mean 0.6344, std 0.0105, range 0.6186 to 0.6505 |
| 2b | seed 42 before every run | 10 | 0.5914 in all 10 runs, std 0.0000 |
| 2c | five seeds: 42, 0, 1, 7, 2024 | 1 value per seed (2 repetitions each for the four new seeds, identical) | mean 0.6362, std 0.0259, range 0.5914 to 0.6580 |

Per-run values, Step 2 (no seed): 0.6415, 0.6467, 0.6207, 0.6505, 0.6374, 0.6389, 0.6305, 0.6311, 0.6186, 0.6285.

Per-seed values, Step 2c: seed 42: 0.5914; seed 0: 0.6484; seed 1: 0.6427; seed 7: 0.6406; seed 2024: 0.6580.

Step 2 also repeats the Policy A measurement of (7, 2) in the corrected ranking-stability study of this folder (mean 0.6327, std 0.0146, N=10); the two sets agree.

## Reading

1. Fixing the seed from the driver makes one evaluation fully repeatable on this CPU machine (Step 2b): ten runs with seed 42 give bit-identical validation accuracies at every epoch.
2. Repeatable is not the same as reliable (Step 2c). Changing the seed value moves the score of the same candidate by an amount of the same order as the unseeded run-to-run spread. Algorithm 3 evaluates each candidate once, with whatever seed is in force, so a fixed seed hides the noise behind a reproducible number instead of reducing it.
3. On the size of the effect: the log reports a ratio of 2.47 between the across-seed std (0.0259) and the unseeded std (0.0105). That ratio rests on five values and is driven by seed 42, whose score (0.5914) lies below the lowest unseeded run (0.6186). Without seed 42, the four other seeds have a std of about 0.0078. The supported statement is "of the same order", not "2.47 times larger".

Conclusion: seed control does not make Algorithm 3's comparisons more reliable. Together with the Policy B result, this leaves the evaluation criterion itself as the remaining lever for Finding A.1.

## Limits

One architecture, one dataset (VWW), one CPU machine. Five seed values. The unseeded spread (std about 0.01 on the 3-epoch score of one candidate) is measured here for (7, 2) only.

## Files

In [`scripts/`](./scripts/), next to the stratified `GatewayNAS.py` and `measure_noise_decomposition_v5.py` they import:

- `a2_step2_unseeded_baseline.py` - Step 2, ten unseeded runs (reuses `measure_architecture()` from `measure_noise_decomposition_v5.py`).
- `a2_step2b_seed_hypothesis_test.py` - Step 2b, ten runs with seed 42.
- `a2_step2c_seed_choice_variance.py` - Step 2c, four new seeds, two runs each.

Log excerpts (Keras progress lines removed; raw logs are not versioned): [`a2_step2_summary.log`](./a2_step2_summary.log), [`a2_step2b_summary.log`](./a2_step2b_summary.log), [`a2_step2c_summary.log`](./a2_step2c_summary.log).

The dataset path and the manifest path are written inside the scripts and in `GatewayNAS.py`, as for the other scripts of this folder.
