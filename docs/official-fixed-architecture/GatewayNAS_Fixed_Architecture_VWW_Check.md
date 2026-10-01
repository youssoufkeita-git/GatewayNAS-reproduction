# GatewayNAS - Fixed-Architecture Reproduction Check: Official Code, Paper's Own VWW Architecture (k=8,c=3)

*Does training the paper's own architecture, with the plain official code and nothing else changed, land close to the paper's claimed accuracy?*

Youssouf Keita - M.Tech Thesis, VLSI Design and Embedded Systems, KIIT University

## 1. Purpose and Scope

This experiment tests a fixed-architecture protocol: instead of letting the Algorithm 1-3 search run, the architecture is fixed directly to whatever the paper itself reports for Visual Wake Words, not whatever this project's own search found, and trained directly, repeated several times, to observe the result.

The reason: this project's own Algorithm 3 search had previously converged to (k=7, c=2), reaching 76.14% test accuracy, against the paper's own reported 78.3% for its closest comparable architecture, (k=8, c=3) (Table IV, L412KBU3 target). This experiment isolates one variable: does the accuracy gap come from the search finding a different architecture than the paper's own, or does even the paper's own architecture, trained with the official code, fall short of 78.3%?

This is a separate line of work from the thesis's main investigation (the audit, the C.2 fix, the Policy B and seed-control findings). It uses none of that project's own corrections.

## 2. Methodology

This experiment uses 100% the official paper and the official repository, not any reconstruction or correction produced elsewhere in this project. Concretely:

- The GatewayNAS.py used is the plain, unmodified official file (the same one this project's audit documents as "the official, unmodified file, as cloned from AndreaMattiaGaravagno/GatewayNAS"), confirmed at the start of every run by checking that `load_training_and_validation_sets` has no `split` parameter. This file loads data with a single call to `tf.keras.utils.image_dataset_from_directory` on the full training folder, with an internal `validation_split`, seed 11, no manifests, no stratification.
- Algorithm 1-3 search never runs. The architecture is written directly into `resulting_architecture.json` as `{"k": 8, "c": 3}` before each repeat, then the official, unmodified `train_resulting_architecture(16, 0.01, 100)` and `test_tflite_model` methods are called exactly as published, never re-implemented.
- A dedicated, isolated working folder (separate from every other script in this project) was used, specifically to avoid a file mix-up this project has hit before, where a working copy of `GatewayNAS.py` gets silently replaced by a stratified version built for other experiments. This precaution caught a real instance of exactly that mistake before the first repeat: the copy of `GatewayNAS.py` had been locally modified to the stratified version, was caught by the split-parameter check, and was restored from source control before any repeat ran.
- Each repeat's outputs (trained model, quantized TFLite model, RAM/Flash measurement) are saved to its own folder so no repeat overwrites another.
- All five repeats used identical settings: same architecture, same training protocol, same real datasets, same machine, CPU only.

## 3. Protocol

| Setting | Value |
|---|---|
| Architecture | (k=8, c=3), fixed directly, no search |
| Training | 100 epochs, batch size 16, learning rate 0.01, Adam |
| Data loading | Official `image_dataset_from_directory`, internal `validation_split=0.3`, seed 11 |
| Training set | 115,228 images total (80,660 used for training, 34,568 for validation) |
| Test set | Real held-out `mini_val`, 8,059 images |
| Footprint measurement | Real `stm32tflm` binary on the actual deployed `.tflite` file |
| Repeats | 5, run sequentially, no other change between them |

## 4. Results

| Repeat | Test accuracy | Gap to paper's 78.3% | Training wall-clock |
|---|---|---|---|
| 1 | 75.51% | -2.79 pp | 2h46 |
| 2 | 74.82% | -3.48 pp | 2h43 |
| 3 | 75.60% | -2.70 pp | 2h40 |
| 4 | 74.23% | -4.07 pp | 3h15 |
| 5 | 74.65% | -3.65 pp | 2h38 |

**Mean: 74.96%. Spread (max-min): 1.38 percentage points. Standard deviation: 0.58 percentage points. Zero of five repeats reach the paper's claimed value; the closest (Repeat 3) still falls 2.70 percentage points short.**

RAM and Flash were identical across all five repeats (RAM 31,744 B, Flash 19,240 B, measured via `stm32tflm` on the actual deployed model), as expected since the architecture never changes.

## 5. Comparison

| | Test accuracy | RAM | Flash | Latency | MACC |
|---|---|---|---|---|---|
| Paper's own claim for (8,3) (Table IV, L412KBU3 target) | 78.3% | 31 KiB (31,744 B) | 18.8 KiB (~19,251 B) | 79.1 ms | 2 MM |
| This experiment, (8,3), range across 5 repeats | 74.23% - 75.60% (mean 74.96%) | 31,744 B | 19,240 B | not measured on-target here | not measured here |
| This project's own search result, (7,2) | 76.14% | 28,672 B | 9,704 B | 74.478 ms | 1,448,482 |

Paper values for (8,3) are transcribed from this project's own `docs/tables/table_IV.md`, itself sourced from the paper's Table IV; the paper's PDF text layer does not carry table cell values directly, only captions.

## 6. Observations

These are observations on the numbers above, not a settled conclusion.

The paper reports a single value, 78.3%, for (8,3); it is not itself an average of multiple runs. The relevant comparison is therefore not this experiment's mean against that single value, but whether 78.3% falls within the range this experiment actually produces across independent repeats. It does not: zero of five repeats reach 78.3%, and the closest repeat still falls 2.70 percentage points short. Because the gap holds on every one of five independent training runs rather than appearing in only some of them, it looks more like a systematic difference between this reproduction and the paper's own setup than like ordinary training noise.

The RAM and Flash measured here for (8,3) match the paper's own claimed values for the same architecture almost exactly: 31,744 B measured here versus 31,744 B (31 KiB) claimed, and 19,240 B measured here versus approximately 19,251 B (18.8 KiB) claimed. Since this project's footprint measurement (via `stm32tflm` on the actual deployed `.tflite` file) independently lands on essentially the same numbers as the paper's own reported figures, the architecture itself and the quantized model's structure appear to match the paper's own (8,3) closely. This narrows the likely source of the accuracy gap away from a structural or measurement-tool difference and toward something in the training protocol, the data itself, or another factor not tested here.

Candidate factors not tested in this experiment include data preprocessing details, the exact augmentation or checkpoint-selection procedure, or other protocol specifics not fully stated in the paper. The deployment target used for on-target latency (STM32F401RE here versus the paper's STM32L412KBU3) does not affect the accuracy figure itself and is noted for completeness only.

A second observation: this project's own search, which found a different architecture, (7,2), reached 76.14%, closer to the paper's claimed value for (8,3) than this experiment's own repeats of (8,3) itself got. Repeating (7,2) the same way, several times, would be needed before treating that single number as more than one data point.

## 7. Caveats

- Five repeats is a modest sample for estimating a standard deviation precisely.
- All training was done on one machine, CPU only; no cross-machine or cross-environment comparison was made.
- This experiment does not control random seeds (that is the separate, already-documented A.2 investigation) - each repeat's variation includes ordinary weight-initialization and data-shuffling noise.
- The paper's Table IV entry for (8,3) targets a different microcontroller (STM32L412KBU3) than the one used for footprint measurement here (matching this project's STM32F401RE target throughout); the accuracy figure itself should not depend on the deployment target, but this is noted for completeness.

## 8. Status

Data collection complete for VWW at (k=8,c=3), five repeats. Extension to CIFAR-10, Melanoma, and CWRU under the same fixed-architecture, official-code-only protocol is planned as the next step, to be completed before the thesis write-up.
