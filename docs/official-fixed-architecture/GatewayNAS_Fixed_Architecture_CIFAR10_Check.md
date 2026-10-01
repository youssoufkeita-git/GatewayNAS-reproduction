# GatewayNAS - Fixed-Architecture Reproduction Check: Official Code, Paper's Own CIFAR-10 Architecture (k=13,c=4)

*Does training the paper's own architecture, with the plain official code and nothing else changed, land within the range this reproduction itself produces?*

Youssouf Keita - M.Tech Thesis, VLSI Design and Embedded Systems, KIIT University

## 1. Purpose and Scope

This experiment extends the fixed-architecture protocol already applied to Visual Wake Words (see `GatewayNAS_Fixed_Architecture_VWW_Check.md`) to a second dataset, CIFAR-10. The architecture is fixed directly to the paper's own reported architecture for CIFAR-10, (k=13, c=4), rather than whatever this project's own search found, and trained directly, repeated five times, to observe the result.

This project's own Algorithm 3 search had previously converged to (k=15, c=4) for CIFAR-10, reaching 71.18% test accuracy, against the paper's own reported 70.9% for its closest comparable architecture, (k=13, c=4) (Table IV, L412KBU3 target). As with VWW, this experiment isolates one variable: does the paper's own architecture, trained with the official code and nothing else changed, reproduce close to 70.9%?

This is a separate line of work from the thesis's main investigation (the audit, the C.2 fix, the Policy B and seed-control findings). It uses none of that project's own corrections.

## 2. Methodology

This experiment uses 100% the official paper and the official repository, not any reconstruction or correction produced elsewhere in this project. Concretely:

- The GatewayNAS.py used is the plain, unmodified official file, identical to the one used for the VWW check and confirmed at the start of every run by checking that `load_training_and_validation_sets` has no `split` parameter.
- Algorithm 1-3 search never runs. The architecture is written directly into `resulting_architecture.json` as `{"k": 13, "c": 4}` before each repeat, then the official, unmodified `train_resulting_architecture(16, 0.01, 100)` and `test_tflite_model` methods are called exactly as published, never re-implemented.
- The same dedicated, isolated working folder used for the VWW check was reused, with per-dataset-prefixed output folders (`cifar10_repeat_N/`) so results from different datasets never overwrite one another.
- All five repeats used identical settings: same architecture, same training protocol, same real dataset, same machine, CPU only.

## 3. Protocol

| Setting | Value |
|---|---|
| Architecture | (k=13, c=4), fixed directly, no search |
| Training | 100 epochs, batch size 16, learning rate 0.01, Adam |
| Data loading | Official `image_dataset_from_directory`, internal `validation_split=0.3`, seed 11 |
| Training set | 50,000 images total, 10 classes (35,000 used for training, 15,000 for validation) |
| Test set | Real held-out test set, 10,000 images |
| Footprint measurement | Real `stm32tflm` binary on the actual deployed `.tflite` file |
| Repeats | 5, run sequentially, no other change between them |

## 4. Results

| Repeat | Test accuracy | Gap to paper's 70.9% | Training wall-clock |
|---|---|---|---|
| 1 | 70.96% | +0.06 pp | 1h13 |
| 2 | 70.08% | -0.82 pp | 1h16 |
| 3 | 69.37% | -1.53 pp | 1h22 |
| 4 | 71.32% | +0.42 pp | 1h11 |
| 5 | 70.42% | -0.48 pp | 1h12 |

**Mean: 70.43%. Spread (max-min): 1.95 percentage points. Standard deviation: 0.76 percentage points. Two of five repeats (1 and 4) exceed the paper's claimed value; the paper's value, 70.9%, falls inside the observed range (69.37% to 71.32%).**

RAM and Flash were identical across all five repeats (RAM 22,016 B, Flash 66,736 B, measured via `stm32tflm` on the actual deployed model), as expected since the architecture never changes.

## 5. Comparison

| | Test accuracy | RAM | Flash |
|---|---|---|---|
| Paper's own claim for (13,4) (Table IV, L412KBU3 target) | 70.9% | 21.5 KiB (22,016 B) | 65.2 KiB (~66,765 B) |
| This experiment, (13,4), range across 5 repeats | 69.37% - 71.32% (mean 70.43%) | 22,016 B | 66,736 B |
| This project's own search result, (15,4) | 71.18% | not recorded in this comparison | not recorded in this comparison |

Paper values for (13,4) are transcribed from this project's own `docs/tables/table_IV.md`, itself sourced from the paper's Table IV; the paper's PDF text layer does not carry table cell values directly, only captions.

## 6. Observations

These are observations on the numbers above, not a settled conclusion.

Unlike the VWW check, where zero of five repeats reached the paper's claimed value, the paper's claimed 70.9% for CIFAR-10 falls squarely inside the range this experiment itself produces: two of five repeats exceed it, three fall short, and the spread of the five repeats (69.37% to 71.32%) comfortably contains it. On this dataset, the paper's own figure looks like an ordinary draw from the same distribution of outcomes this reproduction generates, not a value this reproduction systematically falls short of.

The RAM and Flash measured here for (13,4) match the paper's own claimed values for the same architecture almost exactly, the same pattern already observed for VWW: 22,016 B measured here versus 22,016 B (21.5 KiB) claimed, an exact match, and 66,736 B measured here versus approximately 66,765 B (65.2 KiB) claimed, within 29 bytes. This is consistent with the architecture and quantized model structure matching the paper's own (13,4) closely.

This contrast between the two datasets is itself worth noting: the same protocol, the same official code, and the same methodology produce a reproducible gap on VWW but not on CIFAR-10. This suggests whatever drives the VWW gap is not a generic property of the fixed-architecture protocol itself, but something specific to VWW, its data, or its particular training dynamics, since CIFAR-10 under the identical procedure reproduces cleanly.

## 7. Caveats

- Five repeats is a modest sample for estimating a standard deviation precisely, and for judging whether a single published value lies inside or outside the natural range of outcomes.
- All training was done on one machine, CPU only; no cross-machine or cross-environment comparison was made.
- This experiment does not control random seeds; each repeat's variation includes ordinary weight-initialization and data-shuffling noise.
- The paper's Table IV entry for (13,4) targets a different microcontroller (STM32L412KBU3) than the one used for footprint measurement here (STM32F401RE); the accuracy figure itself should not depend on the deployment target, but this is noted for completeness.

## 8. Status

Data collection complete for CIFAR-10 at (k=13,c=4), five repeats. Extension to Melanoma and CWRU under the same fixed-architecture, official-code-only protocol is planned as the next step.
