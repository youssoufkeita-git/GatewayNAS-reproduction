# GatewayNAS - Fixed-Architecture Reproduction Check: Official Code, Paper's Own Melanoma Architecture (k=9,c=4)

*Does training the paper's own architecture, with the plain official code and nothing else changed, land within the range this reproduction itself produces?*

Youssouf Keita - M.Tech Thesis, VLSI Design and Embedded Systems, KIIT University

## 1. Purpose and Scope

This experiment extends the fixed-architecture protocol already applied to Visual Wake Words and CIFAR-10 (see the corresponding notes in this folder) to a third dataset, the Melanoma Skin Cancer dataset. The architecture is fixed directly to the paper's own reported architecture for Melanoma, (k=9, c=4), rather than whatever this project's own search found, and trained directly, repeated five times, to observe the result.

This project's own Algorithm 3 search had previously converged to (k=12, c=5) for Melanoma, reaching 92.10% test accuracy, against the paper's own reported 90% for its closest comparable architecture, (k=9, c=4) (Table IV, L412KBU3 target). As with the other two datasets, this experiment isolates one variable: does the paper's own architecture, trained with the official code and nothing else changed, reproduce close to 90%?

This is a separate line of work from the thesis's main investigation (the audit, the C.2 fix, the Policy B and seed-control findings). It uses none of that project's own corrections.

## 2. Methodology

This experiment uses 100% the official paper and the official repository, not any reconstruction or correction produced elsewhere in this project. Concretely:

- The GatewayNAS.py used is the plain, unmodified official file, identical to the one used for the VWW and CIFAR-10 checks and confirmed at the start of every run by checking that `load_training_and_validation_sets` has no `split` parameter.
- Algorithm 1-3 search never runs. The architecture is written directly into `resulting_architecture.json` as `{"k": 9, "c": 4}` before each repeat, then the official, unmodified `train_resulting_architecture(16, 0.01, 100)` and `test_tflite_model` methods are called exactly as published, never re-implemented.
- The same dedicated, isolated working folder used for the other two checks was reused, with per-dataset-prefixed output folders (`melanoma_repeat_N/`) so results from different datasets never overwrite one another.
- All five repeats used identical settings: same architecture, same training protocol, same real dataset, same machine, CPU only.

## 3. Protocol

| Setting | Value |
|---|---|
| Architecture | (k=9, c=4), fixed directly, no search |
| Training | 100 epochs, batch size 16, learning rate 0.01, Adam |
| Data loading | Official `image_dataset_from_directory`, internal `validation_split=0.3`, seed 11 |
| Training set | 9,605 images total, 2 classes, benign/malignant (6,724 used for training, 2,881 for validation) |
| Test set | Real held-out test set, 1,000 images |
| Footprint measurement | Real `stm32tflm` binary on the actual deployed `.tflite` file |
| Repeats | 5, run sequentially, no other change between them |

## 4. Results

| Repeat | Test accuracy | Gap to paper's 90.0% | Training wall-clock |
|---|---|---|---|
| 1 | 91.40% | +1.40 pp | 0h37 |
| 2 | 91.00% | +1.00 pp | 0h39 |
| 3 | 90.80% | +0.80 pp | 0h36 |
| 4 | 90.90% | +0.90 pp | 0h24 |
| 5 | 90.80% | +0.80 pp | 0h24 |

**Mean: 90.98%. Spread (max-min): 0.60 percentage points. Standard deviation: 0.25 percentage points. Five of five repeats exceed the paper's claimed value; the lowest (Repeats 3 and 5) still clears it by 0.80 percentage points.**

RAM and Flash were identical across all five repeats (RAM 17,408 B, Flash 36,520 B, measured via `stm32tflm` on the actual deployed model), as expected since the architecture never changes.

## 5. Comparison

| | Test accuracy | RAM | Flash |
|---|---|---|---|
| Paper's own claim for (9,4) (Table IV, L412KBU3 target) | 90.0% | 34 KiB (34,816 B) | 35.7 KiB (~36,557 B) |
| This experiment, (9,4), range across 5 repeats | 90.80% - 91.40% (mean 90.98%) | 17,408 B | 36,520 B |
| This project's own search result, (12,5) | 92.10% | not recorded in this comparison | not recorded in this comparison |

Paper values for (9,4) are transcribed from this project's own `docs/tables/table_IV.md`, itself sourced from the paper's Table IV; the paper's PDF text layer does not carry table cell values directly, only captions.

## 6. Observations

These are observations on the numbers above, not a settled conclusion.

All five repeats of (9,4) exceed the paper's claimed 90.0%, by 0.80 to 1.40 percentage points, with the five repeats themselves clustering tightly (0.60 percentage points spread, 0.25 standard deviation, the tightest of the three datasets checked so far). This is a third, distinct pattern alongside VWW (0 of 5 repeats reach the paper's value) and CIFAR-10 (2 of 5 exceed it, paper's value inside the range): on Melanoma, every repeat clears the paper's figure, and the paper's own value sits below the entire observed range rather than inside it.

Flash measured here (36,520 B) is close to the paper's claimed value (approximately 36,557 B, 35.7 KiB), within 37 bytes, consistent with the near-exact Flash matches already seen on VWW and CIFAR-10. RAM does not follow the same pattern here: the measured value (17,408 B) is exactly half of the paper's claimed 34 KiB (34,816 B). This is a genuine open discrepancy, not explained by this experiment, and is flagged rather than glossed over; it does not affect the accuracy comparison above, which is independent of the RAM figure.

Across all three datasets checked so far, the official code and the paper's own architectures reproduce accuracy at or above the paper's claimed value on two of three datasets (CIFAR-10 and Melanoma), and consistently below it on one (VWW). This pattern is more consistent with something specific to VWW than with a general property of the fixed-architecture protocol.

## 7. Caveats

- Five repeats is a modest sample for estimating a standard deviation precisely, and for judging whether a single published value lies inside or outside the natural range of outcomes.
- All training was done on one machine, CPU only; no cross-machine or cross-environment comparison was made.
- This experiment does not control random seeds; each repeat's variation includes ordinary weight-initialization and data-shuffling noise.
- The paper's Table IV entry for (9,4) targets a different microcontroller (STM32L412KBU3) than the one used for footprint measurement here (STM32F401RE); the accuracy figure itself should not depend on the deployment target, but this is noted for completeness.
- The RAM discrepancy noted in Section 6 (measured value exactly half the paper's claimed value) is unexplained and not investigated further in this experiment.

## 8. Status

Data collection complete for VWW, CIFAR-10, and Melanoma, five repeats each. CWRU planned next, under the same protocol.
