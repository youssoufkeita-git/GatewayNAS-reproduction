# GatewayNAS - Fixed-Architecture Reproduction Check: Corrected Final-Training Protocol (VWW, CIFAR-10, Melanoma)

*Does correcting the final-training protocol (batch size and validation split) change where the paper's own value falls relative to the five repeats?*

Youssouf Keita - M.Tech Thesis, VLSI Design and Embedded Systems, KIIT University

## 1. Purpose and Scope

The first round of fixed-architecture checks (VWW, CIFAR-10, Melanoma, CWRU, documented in `docs/official-fixed-architecture/`) used batch_size=16 and a 30% validation split for final training on the three image datasets, mistakenly carried over from the search-phase convention rather than the paper's own stated final-training protocol: batch_size=128, a 10% validation split, learning rate 1e-2, 100 epochs (Section V-D). CWRU, built after the error was found, already used the corrected protocol.

This note documents a second round, under the corrected protocol, for all three image datasets: VWW, CIFAR-10, and Melanoma. The architecture, the data, and the official code are identical to the first round; only batch_size and val_split change. This isolates one question: how much of the earlier gap to the paper's claimed accuracy was the protocol error itself, as opposed to some other factor?

This is the same line of work as the first round, run in a separate folder (`docs/official-fixed-architecture-corrected/`) so neither round's results are overwritten.

## 2. Methodology

Identical to the first round in every respect except the two corrected parameters:

- The GatewayNAS.py used is the same plain, unmodified official file, confirmed at the start of every run to have no `split` parameter.
- Algorithm 1-3 search never runs. The architecture is fixed directly into `resulting_architecture.json`, exactly as in the first round.
- Final training now uses `batch_size=128` and leaves `val_split` at the GatewayNAS constructor's own default, 0.1 (10%), instead of being overridden to 0.3 as the first round mistakenly did.
- Same data, same machine, CPU only, five repeats per dataset, run sequentially.

## 3. VWW: (k=8, c=3)

### 3.1 Results, repeat by repeat, both protocols

| Repeat | Original protocol (batch 16, 30% split) | Gap to 78.3% | Corrected protocol (batch 128, 10% split) | Gap to 78.3% |
|---|---|---|---|---|
| 1 | 75.51% | -2.79 pp | 76.62% | -1.68 pp |
| 2 | 74.82% | -3.48 pp | 75.22% | -3.08 pp |
| 3 | 75.60% | -2.70 pp | 76.61% | -1.69 pp |
| 4 | 74.23% | -4.07 pp | 74.66% | -3.64 pp |
| 5 | 74.65% | -3.65 pp | 76.15% | -2.15 pp |

Paper's claimed value: 78.3%. Zero of five repeats reach it under either protocol. The corrected protocol's worst repeat (74.66%) is close to the original protocol's best repeat (75.60%); the two five-repeat sets shift together toward the paper's value without crossing it.

RAM and Flash are unchanged from the first round (31,744 B / 19,240 B), as expected since the architecture is identical. Training wall-clock dropped substantially under the corrected protocol (approximately 1.11-1.15 hours per repeat, against 2.38-3.25 hours in the first round), consistent with far fewer optimizer steps per epoch at the larger batch size.

## 4. CIFAR-10: (k=13, c=4)

### 4.1 Results, repeat by repeat, both protocols

| Repeat | Original protocol (batch 16, 30% split) | Gap to 70.9% | Corrected protocol (batch 128, 10% split) | Gap to 70.9% |
|---|---|---|---|---|
| 1 | 70.96% | +0.06 pp | 71.03% | +0.13 pp |
| 2 | 70.08% | -0.82 pp | 71.98% | +1.08 pp |
| 3 | 69.37% | -1.53 pp | 71.83% | +0.93 pp |
| 4 | 71.32% | +0.42 pp | 71.61% | +0.71 pp |
| 5 | 70.42% | -0.48 pp | 72.02% | +1.12 pp |

Paper's claimed value: 70.9%. Under the original protocol, three of five repeats fell short of the paper's value. Under the corrected protocol, all five repeats exceed it, and the weakest of the five (71.03%, +0.13 pp) still clears the paper's value, while matching closely the strongest repeat of the original protocol (71.32%, +0.42 pp). The two five-repeat sets barely overlap: the corrected set begins almost exactly where the original set peaked.

RAM and Flash are unchanged from the first round (22,016 B / 66,736 B). Training wall-clock dropped sharply under the corrected protocol (approximately 18-22 minutes per repeat, against roughly 1.1-1.4 hours in the first round).

## 5. Melanoma: (k=9, c=4)

### 5.1 Results, repeat by repeat, both protocols

| Repeat | Original protocol (batch 16, 30% split) | Gap to 90.0% | Corrected protocol (batch 128, 10% split) | Gap to 90.0% |
|---|---|---|---|---|
| 1 | 91.40% | +1.40 pp | 89.60% | -0.40 pp |
| 2 | 91.00% | +1.00 pp | 91.20% | +1.20 pp |
| 3 | 90.80% | +0.80 pp | 90.90% | +0.90 pp |
| 4 | 90.90% | +0.90 pp | 90.30% | +0.30 pp |
| 5 | 90.80% | +0.80 pp | 90.00% | 0.00 pp |

Paper's claimed value: 90.0%. Under the original protocol, all five repeats exceeded it. Under the corrected protocol, four of five repeats still meet or exceed it, but the weakest (89.60%, repeat 1) falls below it, the first time any Melanoma repeat has done so across either protocol. The corrected set is also more spread out than the original (1.60 pp versus 0.60 pp).

RAM and Flash are unchanged from the first round (17,408 B / 36,520 B). Training wall-clock dropped sharply under the corrected protocol (approximately 0.09 hours, about 5.5 minutes, per repeat, against roughly 0.24-0.37 hours in the first round).

## 6. Observations

These are observations on the numbers above, not a settled conclusion.

On VWW and CIFAR-10, the corrected protocol shifted every one of the five repeats upward relative to the original protocol, consistently and without exception. Melanoma does not follow this pattern: two of its five corrected repeats (1 and 5) fall below their original-protocol counterparts, and the corrected set's spread is wider than the original's rather than comparable to it. The uniform-upward-shift observation from VWW and CIFAR-10 does not generalize to all three datasets.

On CIFAR-10, the shift was large enough to move from a mixed outcome (3 of 5 below the paper's value) to a clean one (5 of 5 above it). On VWW, a comparable shift narrowed the gap without closing it (0 of 5 reach the paper's value under either protocol). On Melanoma, where the original protocol already had every repeat above the paper's value, the corrected protocol's different behavior actually introduces a below-paper outcome that was not present before.

Taken together, the three datasets do not support a single simple statement such as "the corrected protocol moves results closer to the paper" or "the corrected protocol increases variance." Each dataset's response to the same protocol change is different in both direction and magnitude. This points toward the protocol correction interacting with something dataset-specific (plausibly dataset size: Melanoma's training set, at 8,645 images after the 10% validation split, is far smaller than VWW's or CIFAR-10's, making its batch-count-per-epoch and gradient-noise characteristics under a 128-batch far more different from its own 16-batch run than is the case for the larger datasets) rather than acting as a uniform correction across any fixed-architecture check.

## 7. Caveats

- Five repeats per protocol per dataset is a modest sample; Melanoma's wider corrected-protocol spread in particular should not be read as a precise estimate from five runs.
- All training was done on one machine, CPU only; no cross-machine or cross-environment comparison was made.
- Neither round controls random seeds; repeat-to-repeat variation within each protocol includes ordinary weight-initialization and data-shuffling noise.
- The hypothesis in Section 6 connecting Melanoma's different behavior to its smaller dataset size is offered as a plausible explanation, not established by this experiment; it was not tested directly.

## 8. Status

VWW, CIFAR-10, and Melanoma complete under the corrected protocol, five repeats each. CWRU already used the corrected protocol from the start in the first round and is not rerun here. This completes the corrected-protocol line of work for all four datasets.

