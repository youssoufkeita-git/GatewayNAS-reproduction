# Reproduction Status

## 1. Objective

This repository records the reproduction study of the GatewayNAS paper, with
emphasis on reproducing the neural architecture search workflow, generating
optimized neural networks, converting them to embedded-friendly formats, and
validating the resulting models on STM32 hardware.

The reproduction focuses on the complete pipeline:

1. dataset preparation;
2. GatewayNAS architecture search;
3. model training;
4. TensorFlow Lite conversion;
5. embedded deployment;
6. hardware validation and profiling.

---

## 2. VWW reproduction completed

The first completed experiment used the Visual Wake Words (VWW)
image-classification task.

The workflow included:

1. inspection and adaptation of the official GatewayNAS implementation;
2. preparation of the VWW data pipeline;
3. GatewayNAS architecture search;
4. model training;
5. export to TensorFlow Lite;
6. preservation of the final artifacts;
7. conversion and deployment with STM32 X-CUBE-AI;
8. physical validation on a NUCLEO-F401RE board;
9. on-target inference profiling.

---

## 3. CIFAR-10 reproduction completed

The second completed experiment used the CIFAR-10 image-classification task.

The workflow included:

1. preparation of the CIFAR-10 dataset pipeline;
2. GatewayNAS architecture generation;
3. final model training;
4. TensorFlow Lite UINT8 quantized conversion;
5. CIFAR-10 test-set evaluation;
6. STM32F401RE deployment using STM32CubeMX and X-CUBE-AI;
7. on-target validation on a NUCLEO-F401RE board.

The final CIFAR-10 model characteristics are:

| Metric | Value |
|---|---:|
| Dataset | CIFAR-10 |
| Test samples | 10,000 |
| Input | (1, 32, 32, 3) uint8 |
| Output | (1, 10) uint8 |
| Model format | TensorFlow Lite UINT8 |
| Model size | 86 KB |
| Classification accuracy | 71.18% |

---

## 4. Melanoma Skin Cancer reproduction completed

The third completed experiment used the Melanoma Skin Cancer
image-classification task (benign vs. malignant).

The workflow included:

1. preparation of the Melanoma dataset pipeline (train/test split);
2. GatewayNAS architecture search under STM32F401RE constraints
   (RAM max 40,960 B, Flash max 131,072 B, MACC max 2,740,000,
   peak power 2.8 mW, input shape 32x32x3);
3. final model training (batch size 16, learning rate 0.01, 100 epochs);
4. TensorFlow Lite UINT8 quantized conversion;
5. Melanoma test-set evaluation;
6. STM32F401RE deployment using STM32CubeMX and X-CUBE-AI;
7. on-target validation on a NUCLEO-F401RE board.

The final Melanoma model characteristics are:

| Metric | Value |
|---|---:|
| Dataset | Melanoma Skin Cancer |
| Classes | Benign, Malignant |
| Input | (1, 32, 32, 3) uint8 |
| Output | (1, 2) uint8 |
| Architecture | k=12, c=5 |
| Model format | TensorFlow Lite UINT8 |
| Weights | 72,188 B |
| Activations | 10,736 B |
| MACC | 1,862,365 |
| Classification accuracy | 92.10% |

---

## 5. Preserved final artifacts

The final experiment artifacts are preserved separately for each
reproduction stage.

For the CIFAR-10 STM32 deployment, the following files are stored:

results/CIFAR10_STM32F401RE/
- accuracy.txt
- hardware_results.txt
- resulting_model.tflite
- stm32ai_analyze.txt
- stm32ai_validate.txt

For the Melanoma STM32 deployment, the following files are stored:

results/Melanoma_STM32F401RE/
- accuracy.txt
- hardware_results.txt
- resulting_model_melanoma.tflite
- stm32ai_analyze.txt
- stm32ai_validate.txt

The repository distinguishes between:

1. final reproducible artifacts used for reported results;
2. development attempts and intermediate versions retained locally as
   research history;
3. values reported from the original GatewayNAS paper.

---

## 6. STM32 hardware validation

The generated TensorFlow Lite models were analyzed and deployed using STM32
AI Tools 8.1.0 on a NUCLEO-F401RE board.

### VWW deployment results

| Metric | Value |
|---|---:|
| Input | (1, 50, 50, 3) uint8 |
| Output | (1, 2) uint8 |
| Parameters | 3,803 |
| Weights | 3,944 B |
| Activations | 11,712 B |
| MACC | 1,448,482 |
| Target | STM32F401xD/E |
| Frequency | 84 MHz |
| Inference time | 74.478 ms/sample |
| Cycles/MACC | 4.32 |

### CIFAR-10 deployment results

| Metric | Value |
|---|---:|
| Input | (1, 32, 32, 3) uint8 |
| Output | (1, 10) uint8 |
| MACC | 2,766,138 |
| Flash | 117.52 KB |
| RAM | 17.35 KB |
| Activations | 12.14 KB |
| Target | STM32F401xD/E |
| Frequency | 84 MHz |
| Inference time | 112.269 ms/sample |

### Melanoma deployment results

| Metric | Value |
|---|---:|
| Input | (1, 32, 32, 3) uint8 |
| Output | (1, 2) uint8 |
| MACC | 1,862,365 |
| Weights | 72,188 B |
| Activations | 10,736 B |
| Firmware Flash (total, incl. runtime) | approx. 236 KB |
| Firmware RAM (total, incl. runtime) | approx. 28 KB |
| Target | STM32F401xD/E |
| Frequency | 84 MHz |
| Inference time | 72.535 ms/sample |

The STM32 applications were successfully built and deployed on the
NUCLEO-F401RE target for all three datasets, with zero build errors and
warnings.

---

## 7. STM32 AI numerical validation

The generated STM32 C models were validated against their TensorFlow Lite
reference models using X-CUBE-AI.

The validation procedure used 10 generated random uint8 input samples with
seed 42.

### VWW validation

Results:

- Cross accuracy: 100%
- RMSE: 0
- MAE: 0
- L2 relative error: 0
- NSE: 100%
- Cosine similarity: 100%

### CIFAR-10 validation

Results:

- Cross accuracy: 100%
- RMSE: 0
- MAE: 0
- Cosine similarity: 100%

### Melanoma validation

Results:

- Accuracy match: 100%
- RMSE: 0
- MAE: 0
- Cosine similarity: 100%

These cross-validation metrics represent numerical agreement between the
TensorFlow Lite reference model and the STM32 implementation. They must not
be interpreted as classification accuracy on the dataset test set.

---

## 8. Model classification accuracy

The classification accuracy is tracked separately from STM32 numerical
validation.

For VWW, the correct accuracy figure is 76.14%, traced directly from the raw
TFLite evaluation log (raw value: 0.761384787194441). An earlier communicated
figure of 76.5% is not traceable to a raw log value and is superseded by
76.14%. The discrepancy between these two figures has not yet been formally
documented or explained and remains an open item (see docs/tables/table_IV.md).

For CIFAR-10, the final TensorFlow Lite UINT8 model was evaluated on the
CIFAR-10 test set containing 10,000 samples and achieved 71.18%
classification accuracy.

For Melanoma, the final TensorFlow Lite UINT8 model was evaluated on the
Melanoma test set and achieved 92.10% classification accuracy.

---

## 9. Paper tables

### Table IV

The reproduced STM32F401RE experiments provide hardware/resource
measurements for embedded deployment, now covering all three completed
datasets (VWW, CIFAR-10, Melanoma). Full paper-vs-reproduction comparisons
are documented in docs/tables/table_IV.md.

The target differs from the ultra-low-power microcontrollers used in the
original paper (L010RBT6, U083RCT6, L412KBU3); therefore, comparisons are
interpreted against the closest (highest-resource) paper row, with hardware
differences explicitly stated.

### Table V

The paper reference rows for MCUNet, MicroNets, ColabNAS, and NanoNAS are
treated as published reference values.

These methods are not automatically reimplemented on the NUCLEO-F401RE
unless the required experimental conditions are reproduced.

The GatewayNAS reproduction results are reported as independent experimental
measurements.

---

## 10. Known scope limitations

Some experiments from the original paper require hardware or measurement
capabilities that are not currently available, including Raspberry
Pi-based experiments (Table VII, pending confirmation from Akshay Padi) and
direct energy/power measurements.

Such experiments are not reported as completed unless the required setup
and measurement procedure are available.

---

## 11. Next reproduction stages

The paper describes experiments across four datasets/tasks:

- Visual Wake Words (VWW) — completed;
- CIFAR-10 — completed with TensorFlow Lite deployment and NUCLEO-F401RE
  hardware validation;
- Melanoma Skin Cancer — completed with TensorFlow Lite deployment and
  NUCLEO-F401RE hardware validation;
- CWRU bearing time-series — to be evaluated, including the time-series
  experiment associated with Table VIII.

Remaining work:

- Build the CWRU time-series data pipeline (Table VIII) — requires a
  dedicated pipeline distinct from the image-classification datasets.
- Complete Table V baseline comparisons.
- Confirm hardware availability (Raspberry Pi + power meter) with Akshay
  Padi to unlock Table VII.
- Formally resolve and document the VWW 76.14% vs. 76.5% accuracy
  discrepancy.
## Table VIII — CWRU (time series) — IN PROGRESS

### Status: data preparation complete, NAS search not yet launched

### Protocol source
GatewayNAS's own paper gives no CWRU preprocessing details (dataset,
sensor, window size, split — none specified). The protocol used here is
corroborated, not explicitly confirmed, via BearingNAS (Garavagno et al.,
2026, arXiv:2607.18287) — same author group, which cites GatewayNAS
directly as reference [27] and reports numbers matching GatewayNAS's
Table VIII exactly:
- Accuracy: 99.50% (same to 2 decimals)
- RAM: BearingNAS states GatewayNAS's footprint is "1.93x larger" than its
  own 7 kiB target -> 7 × 1.93 ≈ 13.51 kiB, matching Table VIII's 13.5 kiB

**Confidence level: strong circumstantial match, not a literal citation of
protocol reuse.** No sentence in either paper states "GatewayNAS reused
this exact CWRU preprocessing." Flagging this here so it isn't mistaken
for a confirmed fact later.

### Retained protocol (from BearingNAS Section IV)
- Dataset: CWRU Bearing Data Center, Drive-End sensor only
- Load condition: 0 HP / 1797 rpm only (single load, not all four)
- Classes (10): Normal + Ball(0.007/0.014/0.021") + InnerRace(0.007/0.014/0.021")
  + OuterRace@3,6,12 o'clock (0.007" only)
- Sampling: downsampled to 12 kHz
- File IDs used (verified directly against
  engineering.case.edu/bearingdatacenter, not from memory):
  97 (Normal, native 48kHz), 105, 118, 130, 144, 156, 169, 185, 209, 222
  (all native 12kHz)
- Segmentation: non-overlapping windows of 512 samples

### Deviation from BearingNAS text (documented, deliberate)
BearingNAS states "200 non-overlapping segments per class, balanced
dataset." The real Normal baseline file (97.mat) is only ~5.08s long
(vs ~10.1-10.2s for the 9 fault files), yielding only 119 non-overlapping
512-sample segments after downsampling to 12kHz — not 200.

**Decision:** rather than introduce undocumented overlap for the Normal
class only (which would break the explicitly-stated "non-overlapping"
property), the segment count was computed dynamically as the minimum
available across all 10 classes (119) and applied uniformly. This
preserves "non-overlapping" and "balanced" exactly as stated; only the
literal number "200" (never justified as significant in either paper) is
not preserved. GatewayNAS's own paper offers no stronger source to defer
to on this specific point.

Resulting dataset: 1190 segments total (119 x 10 classes), 80/20
stratified train/test split (ASSUMPTION — neither paper specifies the
split used to produce Table VIII; BearingNAS's own 70/10/20 chronological
split is BearingNAS's choice for its own experiment, not confirmed for
GatewayNAS).

### Data shape
`x_train.npy`: (950, 1, 512, 1) float32
`y_train.npy`: (950,) int64, classes 0-9, balanced (95/class)
`x_test.npy`: (240, 1, 512, 1) float32
`y_test.npy`: (240,) int64, classes 0-9, balanced (24/class)

Verified: DE channel loads correctly (signal range ~[-3.3, 3.7], not flat),
kernel dimensionality for time series confirmed as 1x3 (1D conv) via
BearingNAS Section III.B, distinct from the 3x3 (2D) kernels used for the
image datasets (VWW/CIFAR-10/Melanoma) in GatewayNAS.

### Preprocessing script
`active/src/preprocessing/prepare_cwru.py`

### Target hardware (confirmed from official search_with_time_series.py)
STM32-L010RBT6: RAM upper bound 20480 B, Flash upper bound 131072 B,
MACC upper bound 750000, peak power 2.8 W, no time/energy budget
(search machine: Raspberry Pi 4 in the paper; our search will run under
WSL2/conda env `gatewaynas`).

### Next step
Launch `GatewayNAS.search()` via `search_with_time_series.py`, pointed at
the prepared `.npy` files. Per the project's ablation-first principle:
architecture (6,4) from the published Table VIII must NOT be imposed —
whatever architecture our search converges to is our reproduction result.
## Table VIII — CWRU — Run 1 results (epochs_to_evaluate = 3, official default)

### Search outcome
- Architecture found: **(k=2, c=6)** — not (6,4) as published. Per our agreed
  protocol, this is NOT overridden; it is our reproduction result under the
  conditions of this run.
- Search time: 37 min 16 s (not directly comparable to the paper's 1 h 52 —
  different machine, WSL2/conda vs. the paper's Raspberry Pi 4).
- Final training: 500 epochs, batch_size=512, lr=0.01 (confirmed as the
  correct argument order for `train_resulting_architecture(batch_size,
  learning_rate, epochs)`, GatewayNAS.py line 474).
- Final TFLite (quantized) test accuracy: **92.08%**
  (vs. 99.5% published for architecture (6,4)).

### Discrepancy found: `epochs_to_evaluate` (GatewayNAS.py, line 20)

**Confirmed by direct code inspection** (`grep -n "epoch"
GatewayNAS.py`):

```python
self.epochs_to_evaluate = 3
```

This is a single fixed constant set in `__init__`, applied uniformly to
every dataset type. There is no branch anywhere in `GatewayNAS.py` that
raises this value for time-series inputs.

**This does not match the paper's text**, which states (Section V.D,
Hyperparameters):

> "The maximum validation accuracy of a candidate architecture is
> evaluated after three epochs of training [...] In the case of time
> series the architectures were evaluated after fifty epochs of
> training."

| Parameter | Paper text | Official code (GatewayNAS.py) | Our Run 1 |
|---|---|---|---|
| Search-phase epochs — images | 3 | 3 (line 20 constant) | n/a |
| Search-phase epochs — time series | **50** | **3** (same constant, no branch) | 3 |
| Final-training epochs — time series | 500 | 500 (parameterized, confirmed correct) | 500 |

### What this is — and is NOT — being claimed as

This is recorded as a **verified fact about the code** (the constant is 3,
uniformly, confirmed by direct inspection) plus an **untested hypothesis**
that this contributes to the accuracy gap (92.08% vs. 99.5%). No ablation
has been run yet. Per the project's ablation-first principle, causality is
NOT being asserted here. Candidate architectures with only 3 epochs of
search-time training may have been compared and ranked while under-trained,
which could plausibly bias which (k,c) the search algorithm selected as
best — but this has not been isolated from other possible factors (e.g.
the still-unconfirmed CWRU preprocessing protocol, the 200→119 segment
count deviation already documented, the 80/20 split assumption).

### Next step (planned, not yet executed)

Re-run the search with `epochs_to_evaluate` raised to 50 for this run only
(matching the paper's stated time-series protocol), keeping everything
else identical (same prepared `.npy` files, same hardware constraints,
same final-training call), and compare:
- whether a different (k,c) architecture is selected,
- whether final test accuracy changes,
- search time impact (more epochs per candidate = longer search).

This constitutes the ablation needed before drawing any conclusion about
whether `epochs_to_evaluate` explains part of the gap to the published
99.5%.
## Table VIII — CWRU — Run 2 (ablation: epochs_to_evaluate = 50)

### Setup
Single-variable change from Run 1: `epochs_to_evaluate` raised from 3
(official default) to 50 (matching the paper's stated time-series
protocol), keeping everything else identical — same prepared `.npy`
files (119 segments/class, 80/20 split), same hardware constraints
(STM32-L010RBT6), same final-training call
(`train_resulting_architecture(512, 0.01, 500)`).

Run 1 archived at: `repro/results/run1_3epochs/` (architecture JSON,
TFLite model, and the exact `GatewayNAS.py` used).

### Result

| | Run 1 (epochs_to_evaluate=3) | Run 2 (epochs_to_evaluate=50) |
|---|---|---|
| Architecture found | (k=2, c=6) | (k=4, c=6) |
| Search time | 37 min 16 s | 2 h 05 min 50 s |
| Final TFLite test accuracy | 92.08% | 88.75% |

Published Table VIII (for reference, not a target to reproduce by
construction): architecture (6,4), 99.5% accuracy.

### Interpretation — hypothesis NOT confirmed

The hypothesis going into this ablation was: "epochs_to_evaluate=3 is too
short to reliably rank candidate architectures during search, and raising
it to 50 (as the paper states for the time-series case) should move the
result closer to the published (6,4) / 99.5%."

**This is not what was observed.** With 50 epochs:
- The found architecture changed (k: 2→4) but did not converge toward
  (6,4).
- Final accuracy DECREASED (92.08% → 88.75%), not increased.

This does not support the hypothesis in its simple form. Two
non-exclusive, UNCONFIRMED possibilities are noted for further
investigation, not asserted as fact:

1. `epochs_to_evaluate` is likely not the dominant factor behind the gap
   to the published 99.5%. The more probable candidates remain the ones
   already flagged as unconfirmed: the CWRU preprocessing protocol
   (corroborated via BearingNAS, not literally confirmed), the 80/20
   split assumption, and the 200→119 segment-count deviation.
2. Several Run 2 candidates show signs of severe overfitting during the
   50-epoch search phase (train loss collapsing toward ~0.0001 while
   val_loss climbs to 5-7, e.g. candidates around k=8,c=5 / k=8,c=6).
   Since the search's candidate-selection criterion is based on
   validation loss/accuracy during these epochs, it's possible the
   selection process is picking architectures that fit a particular
   validation split well without generalizing better to the true test
   set — a different failure mode than the one the ablation intended to
   isolate.

### Explicit limitation
This is a single comparison (n=1 per condition). No conclusion about
`epochs_to_evaluate` causing or not causing the accuracy gap should be
drawn from one run each. Proper isolation would require repeated runs
with different random seeds under each condition to separate genuine
effect from run-to-run noise. This was not done here, per the project's
ablation-first / no-premature-causality principle.

### Next step
Investigate the CWRU preprocessing protocol and split assumptions more
directly, since the epochs_to_evaluate ablation did not explain the gap
and those items remain the strongest unconfirmed candidates.
## Table VIII — CWRU — Run 3 (stratified split, epochs_to_evaluate = 3)

### Setup
Patch applied: `patch_stratified_split_v3.py` (see
`patch_stratified_split_v3.py` in `active/official_source/`, backup of
pre-patch file at `GatewayNAS.py.bak_before_stratify_v3_patch`).

Two changes from the unpatched code, verified functionally before this
run:
1. `__init__` computes a stratified train/val split ONCE (stored as
   `self.train_idx` / `self.val_idx`), instead of the previous behavior
   where `tf.keras.utils.split_dataset()` was called fresh (no seed)
   inside `load_time_series_train_and_val()` on every call — meaning
   every candidate architecture during search was previously evaluated
   on a DIFFERENT, uncontrolled validation partition.
2. Verified functionally: 855 train / 95 val (exact same sizes as the
   unpatched split), 9-10 samples/class in validation (vs. 5-12 observed
   on a single unpatched draw, and 1-19 range measured across 100 draws
   of the unpatched split), and identical val set returned across
   repeated calls (confirms the comparability fix).

Single variable changed vs. Run 1: split is now fixed and stratified.
`epochs_to_evaluate` kept at 3 (same as Run 1) to isolate this one
variable.

### Result
- Architecture found: **(k=1, c=1)** — the smallest architecture in the
  entire search space.
- Final TFLite test accuracy: **57.08%**

| | Run 1 (unstratified, 3ep) | Run 2 (unstratified, 50ep) | Run 3 (stratified fixed, 3ep) |
|---|---|---|---|
| Architecture | (2,6) | (4,6) | (1,1) |
| Accuracy | 92.08% | 88.75% | 57.08% |

### Analysis: legitimate selection, but exposes a deeper problem

Inspected the raw per-candidate search log
(`grep -B2 "max_val_acc" cwru_nas_search_stratified_*.log`) and the
selection code (`GatewayNAS.py`, ~lines 450-470: greedy max-`max_val_acc`
over the sequential scan, no tolerance margin).

Across the visible candidates, `max_val_acc` ranges roughly 0.095-0.316
— for a 10-class problem where random guessing already gives ~0.10.
Nearly the entire search space is performing close to chance level after
only 3 epochs. (k=1,c=1) was selected because it showed 0.316, the
highest value encountered during the sequential scan — this is a correct
and bug-free application of the selection code, not an implementation
error.

**Working (unconfirmed) interpretation:** with only 3 epochs and a
validation set of ~9-10 samples/class, the measurement window is narrow
enough that most candidates are still near chance level, so small
differences between them (e.g. 0.28 vs 0.32) plausibly reflect sampling
noise more than genuine architecture quality differences. In Run 1
(unstratified, different validation partition per candidate), this same
noise existed but happened to be "shuffled" differently across
candidates each time — which may have led, by chance, to a selection
((2,6)) that generalized better on the true held-out test set (92%),
without the selection criterion itself having been more reliable.

In other words: fixing comparability (Run 3) was the methodologically
correct thing to do, but it surfaces a deeper issue -- at 3 epochs, the
validation signal may be too weak to reliably distinguish candidate
architectures, stratified or not.

### Explicit limitation
Single run per condition again (n=1). No causal conclusion is drawn.
The "near chance level at 3 epochs" observation is read directly off
the log, not inferred; the claim that this explains why Run 3's greedy
pick generalized worse than Run 1's is an unconfirmed working hypothesis.

### Next step
Run 4: combine both corrections tested so far — stratified fixed split
(from Run 3) AND epochs_to_evaluate=50 (from Run 2) — since neither
correction alone closed the gap to the published 99.5%, and this
combination (closer to the paper's stated text: stratified data handling
implied, 50 epochs for time-series search) has not yet been tested.
## Table VIII — CWRU — Run 4 (stratified fixed split + epochs_to_evaluate = 50)

### Setup
Combination of both corrections tested individually in Run 2
(epochs_to_evaluate=50) and Run 3 (stratified fixed split), run together
for the first time. Confirmed active before launch:
`epochs_to_evaluate = 50` (GatewayNAS.py line 20) and the stratified
split patch (line 36 onward, `patch_stratified_split_v3.py`).

### Infrastructure incident during this run (documented for completeness)
The first launch attempt crashed with `Bus error (core dumped)` followed
by WSL2 filesystem I/O errors on basic commands (`ls`, `tail`, `clear`,
`df`). Root cause: Windows `C:` drive was down to 1.18 GB free (out of
393 GB), caused by the WSL2 virtual disk (`ext4.vhdx`, hosted on `C:`)
having grown to ~86.6 GB without ever shrinking automatically — a known
WSL2 behavior (the vhdx file grows on writes but doesn't reclaim space
after deletions inside the Linux filesystem). Fixed via `diskpart
compact vdisk` on the vhdx file (no data loss; all `.npy` files and
archived Run 1/2/3 results verified via `md5sum`/directory listing
unaffected before and after). This freed C: to 13.65 GB. A second
launch attempt failed instantly (`ModuleNotFoundError:
tensorflow_model_optimization`) because the conda environment was still
on `(base)` after reopening WSL post-compaction, not `(gatewaynas)` —
unrelated to the disk issue, just not re-activated. Third attempt
(`retry2`) ran to completion successfully.

Noting for future runs: monitor `df -h /mnt/c` periodically during long
searches, and double-check `conda activate gatewaynas` after any WSL
restart before launching.

### Result
- Architecture found: **(k=4, c=4)**
- Search time: 1 h 59 min 40 s
- Final TFLite test accuracy: **91.67%**

### Full 4-run comparison

| | Run 1 (unstratified, 3ep) | Run 2 (unstratified, 50ep) | Run 3 (stratified fixed, 3ep) | Run 4 (stratified fixed, 50ep) |
|---|---|---|---|---|
| Architecture | (2,6) | (4,6) | (1,1) | (4,4) |
| Search time | 37 min 16 s | 2 h 05 min 50 s | ~40 min | 1 h 59 min 40 s |
| Final accuracy | 92.08% | 88.75% | 57.08% | **91.67%** |

Published Table VIII (reference, not a target imposed on our search):
architecture (6,4), 99.5% accuracy.

### Interpretation — still no causal conclusion, but a useful pattern

Run 4, despite having the most methodologically sound search procedure
of the four (fair inter-candidate comparison via the fixed stratified
split, AND a stronger per-candidate training signal via 50 epochs,
matching the paper's stated time-series protocol), lands at 91.67% —
close to but not exceeding Run 1's 92.08%, which had neither correction.
Run 1 and Run 4 select entirely different architectures ((2,6) vs (4,4))
yet reach similar final accuracy.

This pattern suggests, as a working hypothesis and NOT a confirmed
conclusion: `epochs_to_evaluate` and the stratification bug likely do
NOT explain the bulk of the remaining gap to the published 99.5%. Since
neither individually (Run 2, Run 3) nor combined (Run 4) closed the gap,
the more probable remaining candidates are further upstream: the CWRU
preprocessing protocol itself (corroborated via BearingNAS, never
literally confirmed) and/or the 80/20 train/test split assumption (ours,
never validated against the authors' actual method).

### Explicit limitation
Still n=1 per condition across all four runs. No repeated-seed runs have
been performed to separate genuine effects from run-to-run search
variance. The interpretation above is a working hypothesis based on
the pattern across 4 runs, not a statistically established conclusion.

### Next step
Investigate the CWRU preprocessing protocol and the 80/20 split
assumption more directly, since two rounds of ablation on the search
procedure itself (epochs, stratification) did not close the gap.
## Table VIII — Pipeline Audit (dataset → split → validation → ordering → search space → training → selection → TFLite)

Methodology: for every parameter, cite exactly what the GatewayNAS paper
text says, what the official code (`GatewayNAS.py` /
`search_with_time_series.py`) does, and what our own CWRU adaptation
does. No gap is filled by assumption without saying so explicitly.
Legend: CONFIRMED (paper and code agree) | DISCREPANCY (paper and code
disagree, real and sourced) | CODE-ONLY (only code specifies it, paper
silent) | PAPER-ONLY (only paper specifies it, code silent/generic) |
UNKNOWN (neither source specifies it; ours is an external assumption).

---

### 1. Dataset exact (CWRU)

- **Paper**: Section V.F.4 states only: "The CWRU dataset [52], as a case
  for IIoT application, which consists of accelerometer data coming from
  rolling bearings with different injected faults." No sensor position,
  no load condition, no class count, no sampling rate, no segment length
  anywhere in the GatewayNAS paper text.
- **Code**: `search_with_time_series.py` expects pre-made `.npy` files
  under `../datasets/CWRU/` with shape `(batch, 1, n_samples,
  n_channels)`. No preprocessing script exists in the repo, no
  indication of `n_samples`, no dataset construction logic anywhere.
- **Our adaptation**: 10 classes, Drive-End sensor, 0 HP/1797 rpm, 512
  samples/segment, corroborated via BearingNAS (same author group,
  numeric match on accuracy 99.5% and RAM ratio ~13.5 KiB) — **never
  literally confirmed by GatewayNAS itself**.
- **STATUS: UNKNOWN from both paper and code.** External corroboration
  only. Largest remaining source of uncertainty in the whole pipeline.

### 2. Split train/test (outer split, x_train.npy vs x_test.npy)

- **Paper**: never specifies a train/test ratio for any dataset,
  including CWRU. Only mentions "public test set" generically for VWW.
- **Code**: no train/test split logic exists anywhere — the script
  simply loads pre-made `x_train`/`x_test` `.npy` files. Splitting
  happens entirely outside the published code.
- **Our adaptation**: 80/20 stratified by class, seed=42.
  **UNKNOWN/ASSUMED — ours only, no source anywhere.**
- **STATUS: UNKNOWN.** Unchanged since earlier investigation; no new
  information found in this audit.

### 3. Validation split (inner split, during search AND final training)

- **Paper, search phase** (Section V.D): *"The maximum validation
  accuracy of a candidate architecture is evaluated after three epochs
  of training, with **a validation split of 30%** of the training data,
  a batch size of 16, and a learning rate of 1×10⁻³ [...] In the case of
  time series the architectures were evaluated after fifty epochs of
  training."*
- **Paper, final training** (Section V.D): *"The architectures selected
  by the proposed strategy are finally trained for 100 epochs, 500 in
  the case of time series, with **a validation split of 10%**, a batch
  size of 128, and a learning rate of 1e-2 [...] implementing
  validation-based checkpointing."*
- **Code**: `GatewayNAS.__init__` takes a single `val_split` parameter
  (0.1 in `search_with_time_series.py`), reused identically for BOTH the
  search phase (`evaluate_architecture_process`, line ~360) AND final
  training (`train_resulting_architecture_process`, line ~451). No
  separate 30%-for-search / 10%-for-final-training distinction exists
  in the code at all.
- **Our adaptation (all 4 runs so far)**: used `val_split=0.1`
  throughout, inherited from the code's single parameter — meaning
  every run so far used 10% validation during search, when the paper's
  text explicitly calls for 30% during search.
- **STATUS: DISCREPANCY, real and sourced, NEVER TESTED.** This is a
  newly surfaced, concrete, actionable gap distinct from the
  `epochs_to_evaluate` and stratification issues already tested in
  Runs 1-4. Worth testing: use `val_split=0.30` for the search phase
  specifically, while keeping 10% for final training (would require
  extending the stratified-split patch to support two different splits
  for the two phases, since the current patch computes one fixed split
  reused everywhere).

### 4. Ordre des données (shuffling / ordering)

- **Paper**: no mention of shuffling or data ordering specifics
  anywhere.
- **Code (unpatched)**: `x.shuffle(1000).batch(batch_size)` before
  `tf.keras.utils.split_dataset()` — shuffle buffer of 1000 on a ~950
  element dataset effectively shuffles the whole set, but the split
  itself was not stratified (already documented and patched in Run 3).
- **Our patched code**: stratified split computed once via
  `np.random.default_rng(seed=42)`, deterministic and fixed across all
  candidates (fixes the comparability bug documented for Run 3/4).
- **STATUS: no new discrepancy found beyond what Runs 3-4 already
  addressed.** Not an open item.

### 5. Search space / hardware constraints

- **Paper, Table III**: STM32-L010RBT6 — RAM 20 KiB, Flash 128 KiB,
  CoreMark 75.
- **Code**: `ram_upper_bound=20480`, `flash_upper_bound=131072`,
  `MACC_upper_bound=750000` (= CoreMark × 1e4, per the code's own
  comment) — matches Table III exactly.
- **STATUS: CONFIRMED.** Paper and code agree exactly; verified directly
  against the local `search_with_time_series.py` (the three uncommented
  lines match, the two other commented-out constraint blocks are
  presumably for the other two MCU targets, unused here).

### 6. Entraînement (training hyperparameters)

**Search phase:**
| Param | Paper | Code | Our runs |
|---|---|---|---|
| Epochs | 3 (images) / **50 (time series)** | `epochs_to_evaluate=3`, hardcoded, no branch | tested both 3 (Run1/3) and 50 (Run2/4) |
| Learning rate | 1×10⁻³ | `search_learning_rate=0.001` | CONFIRMED, matches |
| Batch size | 16 | `search_batch_size=16` | CONFIRMED, matches |
| Val split | **30%** | 0.1 (see section 3) | 10% used, DISCREPANCY, untested at 30% |

**Final training:**
| Param | Paper | Code (`train_resulting_architecture(512, 0.01, 500)`) | Our runs |
|---|---|---|---|
| Epochs | 100 (images) / **500 (time series)** | 500 | CONFIRMED, matches |
| Learning rate | 1e-2 | 0.01 | CONFIRMED, matches |
| Batch size | **128** | **512** | **512 used in all 4 runs — DISCREPANCY, never tested at 128** |
| Val split | 10% | 0.1 | CONFIRMED, matches |
| Augmentation | random horizontal flips + rotations [-(2/5)π; (2/5)π] | not present in `GatewayNAS.py`'s time-series path (image-only augmentation, N/A for 1D signals) | N/A, correctly not applied (augmentation described in the paper is visibly image-specific) |

**STATUS: two concrete, sourced, untested discrepancies:
val_split during search (30% paper vs 10% used) and batch_size during
final training (128 paper vs 512 used).**

Both scripts (`search_with_images.py`: `train_resulting_architecture(16,
0.01, 1)`, `search_with_time_series.py`: `train_resulting_architecture(512,
0.01, 500)`) diverge from the paper's stated training config even for
images (1 epoch instead of 100, batch 16 instead of 128) — this pattern
supports reading these two scripts as quick-usage demos rather than the
literal configuration used to produce the published tables, since even
Table IV (already reproduced successfully) required deviating from the
demo script's `epochs=1` in `search_with_images.py`.

### 7. Sélection (candidate selection criterion)

- **Paper**: Algorithm 2/3 describe how the search SPACE is built and
  cropped under time/energy budget, but no explicit text found
  describing the exact tie-breaking or selection rule (e.g. whether a
  tolerance margin exists, or it's a strict greedy max).
- **Code**: `evaluate_architecture_process` computes `max_val_acc` per
  candidate; the final selection (`GatewayNAS.py`, ~lines 450-470) picks
  the architecture with the single highest `max_val_acc` encountered
  during the sequential scan — a strict greedy rule, no tolerance
  margin, verified by direct inspection and confirmed by Run 3's
  behavior (picked (1,1) at 0.316 over close competitors at
  0.284-0.295).
- **STATUS: CODE-ONLY**, no paper text found confirming or contradicting
  this specific mechanism.

### 8. TFLite (quantization and on-device measurement)

- **Paper, Section V.E** ("Deployment"): both QAT and PTQ used to obtain
  8-bit quantized models; RAM/Flash measured via `stm32tflm` (part of
  X-CUBE-AI).
- **Code**: `tfmot.quantization.keras.quantize_model()` applied during
  search; `stm32tflm` binary invoked via subprocess for RAM/Flash/MACC
  measurement.
- **Our adaptation**: `stm32tflm` symlinked and confirmed working
  (Run 1 troubleshooting), quantization confirmed present in every run's
  log (`fully_quantize... UINT8` lines).
- **STATUS: CONFIRMED**, both structurally and functionally verified
  across all 4 runs.

---

### Summary: two new, concrete, untested leads surfaced by this audit

1. **Search-phase validation split**: paper says 30%, all 4 runs used
   10% (inherited unchanged from the code's single `val_split`
   parameter). Never isolated or tested.
2. **Final-training batch size**: paper says 128, all 4 runs used 512
   (inherited unchanged from `search_with_time_series.py`'s example
   call). Never isolated or tested.

Both are real, sourced from the paper's explicit text, and diverge from
what every run so far has actually used. Neither has been tested via
ablation, unlike `epochs_to_evaluate` (tested, Run 2/4) and the
stratification bug (tested, Run 3/4).

The dataset construction protocol and the outer train/test split remain
the largest genuinely unresolved unknowns — neither paper nor code says
anything about them, so no amount of code/paper reconciliation can close
that gap; only further corroboration (e.g. contacting the authors) can.
## Table VIII — CWRU — Run 5 (min-max normalization ablation)

### Setup
Isolates the missing "preprocessing cell" (paper Section III.B: min-max
standardization, stated to "improve gradient descent convergence rate")
that was found absent from `GatewayNAS.py`'s `model()` function (only
`BatchNormalization()` between conv layers, no input-level
Rescaling/Normalization layer). Added to `prepare_cwru.py`: min-max
scaling to [0,1], computed on the train set only, applied identically to
test set (no test-set leakage). Verified: `x_train` range exactly
[0.0, 1.0], `x_test` range [-0.0063, 1.0031] (expected — test segments
outside the train set's observed range fall slightly outside [0,1]).

Everything else kept identical to Run 6 (the most paper-aligned config
so far): `epochs_to_evaluate=50`, stratified split 30%/10%
(`patch_stratified_split_v4.py`), final batch_size=128. Single variable
changed vs. Run 6: input data normalization.

Pre-normalization `.npy` files backed up to
`active/datasets/CWRU_unnormalized_backup/` before this run.

### Result
- Architecture found: **(k=9, c=5)**
- Search time: 1 h 42 min 19 s
- Final TFLite test accuracy: **86.25%**

### Full comparison, 7 runs

| | Run 1 | Run 2 | Run 3 | Run 4 | Run 6 | Run 5 (normalized) |
|---|---|---|---|---|---|---|
| Data | raw | raw | raw | raw | raw | **normalized [0,1]** |
| epochs_to_evaluate | 3 | 50 | 3 | 50 | 50 | 50 |
| Validation split | unstratified | unstratified | stratified, 10%/10% | stratified, 10%/10% | stratified, 30%/10% | stratified, 30%/10% |
| Final batch size | 512 | 512 | 512 | 512 | 128 | 128 |
| Architecture | (2,6) | (4,6) | (1,1) | (4,4) | (8,4) | (9,5) |
| Accuracy | 92.08% | 88.75% | 57.08% | 91.67% | 91.67% | **86.25%** |

Published Table VIII (reference only): architecture (6,4), 99.5%.

### Interpretation — hypothesis not confirmed, mild negative result

Normalization did NOT improve accuracy relative to its closest
comparison point (Run 6, identical config otherwise) — it decreased it
slightly (91.67% -> 86.25%). This is the opposite direction from what
the paper's stated justification ("improve gradient descent convergence
rate") would predict.

Two non-exclusive, UNCONFIRMED readings, noted without asserting either:
1. Global min-max normalization (computed once over the whole train set,
   not per-segment or per-class) may have compressed amplitude
   differences between classes that were themselves informative for
   fault classification -- raw accelerometer amplitude can correlate
   with fault severity, and uniform [0,1] rescaling could dilute that
   signal.
2. Simple run-to-run search variance, consistent with the 57-92% spread
   already observed across unrelated configuration changes, without a
   real causal link to normalization specifically.

No ablation with a second seed was run to distinguish these; this
remains a single-run comparison (n=1), same limitation as every prior
run in this series.

### Closing synthesis — 7 runs across the search/training pipeline

Across every combination tested (epochs_to_evaluate: 3 vs 50; validation
stratification: absent vs present; validation split ratio: 10%-only vs
30%/10%; final batch size: 512 vs 128; input normalization: absent vs
min-max [0,1]), final accuracy has ranged 57.08%-92.08%, with the
majority of methodologically-corrected runs (3, 4, 6, 5) clustering in
the 86-92% band. No run has approached 99.5%, and no run has reproduced
the published (6,4) architecture -- six different (k,c) pairs across six
completed searches (Run 1: (2,6), Run 2: (4,6), Run 3: (1,1), Run 4:
(4,4), Run 6: (8,4), Run 5: (9,5)).

**Working conclusion for this chapter of investigation:** the
search/training hyperparameters audited against the paper's text
(epochs, validation handling, batch size, input normalization) do not
appear to be the dominant factor behind the gap to the published 99.5%.
This is a pattern read across 7 single runs, not a statistically proven
claim -- no repeated-seed runs were performed to separate genuine
parameter effects from search-to-search noise.

### Next direction
Shift focus to the one part of the pipeline never verifiable against an
authoritative source: the CWRU dataset construction itself (class
definition, segment selection, and the train/test split), currently
only corroborated via BearingNAS (same author group, strong numeric
match on accuracy and RAM) but never literally confirmed by GatewayNAS's
own paper or code. Considering direct outreach to the authors as a next
step, since further ablation on our own assumptions has reached
diminishing returns without an authoritative reference to compare
against.
## Table VIII — CWRU — Run 6 (full paper-aligned config: epochs=50, split 30%/10%, batch=128)

### Setup
Combines all three discrepancies surfaced by the pipeline audit, tested
together for the first time:
1. `epochs_to_evaluate = 50` (matches paper's stated 50 epochs for
   time-series search, already tested individually in Run 2/4)
2. Two separate stratified splits (`patch_stratified_split_v4.py`):
   30% validation during search, 10% during final training — matching
   the paper's Section V.D text exactly (previously only a single 10%
   split was used throughout, Run 3/4)
3. `batch_size=128` for final training (matches paper's stated batch
   size; previously 512 was used in all runs, inherited unchanged from
   `search_with_time_series.py`'s example call)

Verified functionally before launch: search split 665 train/285 val
(28-29/class), final split 855 train/95 val (9-10/class) — both correct
and distinct.

### Result
- Architecture found: **(k=8, c=4)**
- Search time: 1 h 10 min 19 s
- Final TFLite test accuracy: **91.67%**

### Full 6-run comparison

| | Run 1 | Run 2 | Run 3 | Run 4 | Run 6 |
|---|---|---|---|---|---|
| epochs_to_evaluate | 3 | 50 | 3 | 50 | 50 |
| Validation split | unstratified, single | unstratified, single | stratified fixed, 10% both phases | stratified fixed, 10% both phases | stratified fixed, **30%/10%** |
| Final batch size | 512 | 512 | 512 | 512 | **128** |
| Architecture | (2,6) | (4,6) | (1,1) | (4,4) | (8,4) |
| Accuracy | 92.08% | 88.75% | 57.08% | 91.67% | **91.67%** |

Published Table VIII (reference only): architecture (6,4), 99.5%.

### Interpretation

Run 4 and Run 6 produce IDENTICAL final accuracy (91.67%) despite
different architectures ((4,4) vs (8,4)) and despite Run 6 additionally
correcting two more paper/code discrepancies (search-phase val_split,
final batch_size) on top of what Run 4 already had. This strengthens,
without proving, the working hypothesis already noted after Run 4: none
of the training/search hyperparameters tested so far
(`epochs_to_evaluate`, validation stratification, validation split
ratio, batch size) explain the remaining gap to the published 99.5%.
Across all stratified/corrected runs (3, 4, 6), results cluster in the
57-92% range with no run approaching 99.5%, and no run reproduces the
published (6,4) architecture.

This shifts weight further toward the one part of the pipeline that
has never been directly testable against an authoritative source: the
CWRU dataset construction itself (class definition, sensor, segment
selection, and critically the train/test split), which remains
corroborated only via BearingNAS, never confirmed by GatewayNAS's own
paper or code.

### Explicit limitation
Still n=1 per condition. Six single runs, no repeated-seed statistical
comparison. The "training/search hyperparameters likely aren't the
bottleneck" reading is a pattern-based working hypothesis across 6 data
points, not a proven conclusion.

### Next step (undecided as of this entry)
Two remaining candidate directions, neither yet executed:
- Test the missing input min-max normalization (paper Section III.B
  "preprocessing cell", absent from `GatewayNAS.py`'s `model()` for both
  the image and time-series paths) — planned as "Run 5" but not yet
  launched.
- Investigate the CWRU dataset construction / train-test split directly,
  since six rounds of ablation on the search/training procedure have
  not closed the gap.
