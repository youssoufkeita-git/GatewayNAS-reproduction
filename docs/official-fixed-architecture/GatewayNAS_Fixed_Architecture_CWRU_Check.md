# GatewayNAS - Fixed-Architecture Reproduction Check: Official Code, Paper's Own CWRU Architecture (k=6,c=4)

*Does training the paper's own architecture, with the plain official code and nothing else changed, land within the range this reproduction itself produces?*

Youssouf Keita - M.Tech Thesis, VLSI Design and Embedded Systems, KIIT University

## 1. Purpose and Scope

This experiment extends the fixed-architecture protocol already applied to Visual Wake Words, CIFAR-10, and Melanoma (see the corresponding notes in this folder) to the fourth and final dataset in this line of work, CWRU bearing fault diagnosis. The architecture is fixed directly to the paper's own reported architecture for CWRU, (k=6, c=4), rather than whatever this project's own search found, and trained directly, repeated five times, to observe the result.

This dataset differs from the other three in two respects. First, it is time-series data rather than images, so the official code's time-series data path is used instead of its image path. Second, the paper's Table VIII gives no preprocessing protocol for CWRU at all; the dataset used here follows the protocol reconstructed earlier in this project and corroborated via BearingNAS (arXiv:2607.18287, same author group), not a protocol confirmed word-for-word in the GatewayNAS paper itself. This caveat applies to every CWRU result in this project, not only this check.

This project's own Algorithm 3 search never converged on a single CWRU architecture across its several ablation runs; six different runs produced six different architectures, none matching (6,4). As with the other three datasets, this experiment isolates one variable: does the paper's own architecture, trained with the official code and nothing else changed, reproduce close to the paper's claimed 99.5%?

This is a separate line of work from the thesis's main investigation (the audit, the C.2 fix, the Policy B and seed-control findings). It uses none of that project's own corrections.

## 2. Methodology

This experiment uses 100% the official paper and the official repository for the algorithm itself, not any reconstruction or correction produced elsewhere in this project. Concretely:

- The GatewayNAS.py used is the plain, unmodified official file, identical to the one used for the other three checks, confirmed at the start of every run by checking that `load_training_and_validation_sets` has no `split` parameter.
- Algorithm 1-3 search never runs. The architecture is written directly into `resulting_architecture.json` as `{"k": 6, "c": 4}` before each repeat, then the official, unmodified `train_resulting_architecture(128, 0.01, 500)` and `test_tflite_model` methods are called exactly as published, never re-implemented.
- Training uses the corrected final-training protocol identified before this check was built: batch size 128 and a 10% validation split, matching the paper's own stated final-training hyperparameters (Section V-D), rather than the 30% split and batch size 16 mistakenly carried over from the search-phase convention in the three earlier checks in this folder.
- Data preparation (raw `.mat` files to `x_train.npy`/`y_train.npy`/`x_test.npy`/`y_test.npy`) is a formatting step, not part of the algorithm; the official repository ships no CWRU data or data-preparation script of its own; this is unavoidable for any CWRU experiment, official-code or otherwise. The raw, non-normalized version of the data is used, since inspection of the official `model()` method confirms it applies no input normalization of its own (only `BatchNormalization()` between convolutional layers, which normalizes activations, not raw input); a min-max normalized version of this data exists from an earlier, separate ablation in this project and is deliberately not used here.
- All five repeats used identical settings: same architecture, same training protocol, same data, same machine, CPU only.

## 3. Protocol

| Setting | Value |
|---|---|
| Architecture | (k=6, c=4), fixed directly, no search |
| Training | 500 epochs, batch size 128, learning rate 0.01, Adam |
| Data loading | Official time-series path, `tf.keras.utils.split_dataset`, `val_split=0.1` (10%), no seed (official code's own behavior) |
| Training set | 950 segments, 10 classes, raw (non-normalized) |
| Test set | 240 segments, real held-out |
| Footprint measurement | Real `stm32tflm` binary on the actual deployed `.tflite` file |
| Repeats | 5, run sequentially, no other change between them |

## 4. Results

| Repeat | Test accuracy | Gap to paper's 99.5% | Training wall-clock |
|---|---|---|---|
| 1 | 95.42% | -4.08 pp | 93s |
| 2 | 92.92% | -6.58 pp | 93s |
| 3 | 86.25% | -13.25 pp | 93s |
| 4 | 97.50% | -2.00 pp | 94s |
| 5 | 97.92% | -1.58 pp | 93s |

**Mean: 94.00%. Spread (max-min): 11.67 percentage points. Standard deviation: 4.77 percentage points. Zero of five repeats reach the paper's claimed value; the closest (Repeat 5) still falls 1.58 percentage points short.**

RAM and Flash were identical across all five repeats (RAM 9,216 B, Flash 13,208 B, measured via `stm32tflm` on the actual deployed model), as expected since the architecture never changes.

## 5. Comparison

| | Test accuracy | RAM |
|---|---|---|
| Paper's own claim for (6,4) (Table VIII) | 99.5% | ~13.5 KiB (corroborated estimate, not a literal paper figure; see note below) |
| This experiment, (6,4), range across 5 repeats | 86.25% - 97.92% (mean 94.00%) | 9,216 B |

Unlike the other three datasets, the paper's Table VIII states only the architecture and accuracy for CWRU; it gives no Flash, latency, or MACC figure for this row, and no RAM figure either. The ~13.5 KiB RAM value shown above is not transcribed from the paper; it is a corroborated estimate carried over from this project's earlier CWRU work, derived from BearingNAS's own statement that GatewayNAS's footprint is "1.93x larger" than BearingNAS's own 7 KiB target. No Flash comparison is possible for this dataset.

## 6. Observations

These are observations on the numbers above, not a settled conclusion.

Zero of five repeats reach the paper's claimed 99.5%, the same qualitative pattern as VWW. What is different here is the scale of repeat-to-repeat variation: an 11.67 percentage point spread and a 4.77 standard deviation, far larger than any of the other three datasets (VWW 1.38pp, CIFAR-10 1.95pp, Melanoma 0.60pp). This is consistent with what was visible during training itself: validation accuracy oscillated sharply within single runs, plausibly because the validation set is extremely small (approximately 95 segments, 10% of 950), so each misclassified segment moves the reported accuracy by roughly one percentage point.

The measured RAM (9,216 B) is below the corroborated 13.5 KiB estimate from BearingNAS, but given that estimate is itself derived rather than a literal paper figure, this difference carries less weight than the close RAM matches observed on the other three datasets and is noted rather than interpreted further.

Taken together with the other three checks, this experiment completes the fixed-architecture series: VWW (0 of 5 reach the paper's value, tight spread), CIFAR-10 (2 of 5 exceed it, paper's value inside the range), Melanoma (5 of 5 exceed it), CWRU (0 of 5 reach it, by far the widest spread). No single explanation covers all four patterns; the CWRU-specific factor most likely to matter is the dataset's own small size and the resulting sensitivity of both training and evaluation to which examples land in the validation and test sets, compounded by the unconfirmed preprocessing protocol noted in Section 1.

## 7. Caveats

- Five repeats is a modest sample for estimating a standard deviation precisely, and particularly so here given the unusually wide spread observed.
- All training was done on one machine, CPU only; no cross-machine or cross-environment comparison was made.
- This experiment does not control random seeds; each repeat's variation includes ordinary weight-initialization and data-shuffling noise, likely amplified here by the small validation set.
- The CWRU preprocessing protocol (segment selection, train/test split, class definitions) is reconstructed and corroborated via BearingNAS, not confirmed directly from the GatewayNAS paper; this affects every CWRU result in this project, not only this check.
- The paper's RAM figure used for comparison is a corroborated estimate, not a literal Table VIII value; no Flash, latency, or MACC comparison is possible for CWRU.

## 8. Status

Data collection complete for all four datasets in this line of work: VWW, CIFAR-10, Melanoma, and CWRU, five repeats each.
