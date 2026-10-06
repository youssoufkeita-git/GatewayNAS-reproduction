# GatewayNAS - Fixed-Architecture Reproduction Check: Final-Training Settings of the Paper's Text (VWW, CIFAR-10, Melanoma)

*Does following the paper's text for the final training (batch size and validation split), instead of the official script's settings, change where the paper's own value falls relative to the five repeats?*

Youssouf Keita - M.Tech Thesis, VLSI Design and Embedded Systems, KIIT University

## 1. Purpose and Scope

The sources do not agree on the final training of the image datasets. The paper's text states batch_size=128, a 10% validation split, learning rate 1e-2 and 100 epochs (Section V). The official script `search_with_images.py` calls the final training with batch size 16 and `val_split = 0.3`. This note calls the two readings **reading A** (official script: batch 16, 30% split) and **reading B** (paper's text: batch 128, 10% split).

The first round of fixed-architecture checks (VWW, CIFAR-10, Melanoma, CWRU, documented in `docs/official-fixed-architecture/`) followed reading A on the three image datasets; its CWRU check followed reading B.

This note documents a second round, under reading B, for all three image datasets: VWW, CIFAR-10, and Melanoma. The architecture, the data, and the official code are identical to the first round; only batch_size and val_split change. This isolates one question: how much of the earlier gap to the paper's claimed accuracy depends on which of the two readings is followed, as opposed to some other factor?

This is the same line of work as the first round, run in a separate folder (`docs/official-fixed-architecture-corrected/`) so neither round's results are overwritten.

## 2. Methodology

Identical to the first round in every respect except the two parameters on which the sources differ:

- The GatewayNAS.py used is the same plain, unmodified official file, confirmed at the start of every run to have no `split` parameter.
- Algorithm 1-3 search never runs. The architecture is fixed directly into `resulting_architecture.json`, exactly as in the first round.
- Final training now uses `batch_size=128` and leaves `val_split` at the GatewayNAS constructor's own default, 0.1 (10%), instead of being set to 0.3 as in the official script and in the first round.
- Same data, same machine, CPU only, five repeats per dataset, run sequentially.

## 3. VWW: (k=8, c=3)

### 3.1 Results, repeat by repeat, both protocols

| Repeat | Reading A: official script (batch 16, 30% split) | Gap to 78.3% | Reading B: paper's text (batch 128, 10% split) | Gap to 78.3% |
|---|---|---|---|---|
| 1 | 75.51% | -2.79 pp | 76.62% | -1.68 pp |
| 2 | 74.82% | -3.48 pp | 75.22% | -3.08 pp |
| 3 | 75.60% | -2.70 pp | 76.61% | -1.69 pp |
| 4 | 74.23% | -4.07 pp | 74.66% | -3.64 pp |
| 5 | 74.65% | -3.65 pp | 76.15% | -2.15 pp |

Paper's claimed value: 78.3%. Zero of five repeats reach it under either protocol. Reading B's worst repeat (74.66%) is close to reading A's best repeat (75.60%); the two five-repeat sets shift together toward the paper's value without crossing it.

RAM and Flash are unchanged from the first round (31,744 B / 19,240 B), as expected since the architecture is identical. Training wall-clock dropped substantially under reading B (approximately 1.11-1.15 hours per repeat, against 2.38-3.25 hours in the first round), consistent with far fewer optimizer steps per epoch at the larger batch size.

## 4. CIFAR-10: (k=13, c=4)

### 4.1 Results, repeat by repeat, both protocols

| Repeat | Reading A: official script (batch 16, 30% split) | Gap to 70.9% | Reading B: paper's text (batch 128, 10% split) | Gap to 70.9% |
|---|---|---|---|---|
| 1 | 70.96% | +0.06 pp | 71.03% | +0.13 pp |
| 2 | 70.08% | -0.82 pp | 71.98% | +1.08 pp |
| 3 | 69.37% | -1.53 pp | 71.83% | +0.93 pp |
| 4 | 71.32% | +0.42 pp | 71.61% | +0.71 pp |
| 5 | 70.42% | -0.48 pp | 72.02% | +1.12 pp |

Paper's claimed value: 70.9%. Under reading A, three of five repeats fell short of the paper's value. Under reading B, all five repeats exceed it, and the weakest of the five (71.03%, +0.13 pp) still clears the paper's value, while matching closely the strongest repeat of reading A (71.32%, +0.42 pp). The two five-repeat sets barely overlap: the set under reading B begins almost exactly where the set under reading A peaked.

RAM and Flash are unchanged from the first round (22,016 B / 66,736 B). Training wall-clock dropped sharply under reading B (approximately 18-22 minutes per repeat, against roughly 1.1-1.4 hours in the first round).

## 5. Melanoma: (k=9, c=4)

### 5.1 Results, repeat by repeat, both protocols

| Repeat | Reading A: official script (batch 16, 30% split) | Gap to 90.0% | Reading B: paper's text (batch 128, 10% split) | Gap to 90.0% |
|---|---|---|---|---|
| 1 | 91.40% | +1.40 pp | 89.60% | -0.40 pp |
| 2 | 91.00% | +1.00 pp | 91.20% | +1.20 pp |
| 3 | 90.80% | +0.80 pp | 90.90% | +0.90 pp |
| 4 | 90.90% | +0.90 pp | 90.30% | +0.30 pp |
| 5 | 90.80% | +0.80 pp | 90.00% | 0.00 pp |

Paper's claimed value: 90.0%. Under reading A, all five repeats exceeded it. Under reading B, four of five repeats still meet or exceed it, but the weakest (89.60%, repeat 1) falls below it, the first time any Melanoma repeat has done so across either protocol. The set under reading B is also more spread out than under reading A (1.60 pp versus 0.60 pp).

RAM and Flash are unchanged from the first round (17,408 B / 36,520 B). Training wall-clock dropped sharply under reading B (approximately 0.09 hours, about 5.5 minutes, per repeat, against roughly 0.24-0.37 hours in the first round).

## 6. Observations

These are observations on the numbers above, not a settled conclusion.

On VWW and CIFAR-10, reading B shifted every one of the five repeats upward relative to reading A, consistently and without exception. Melanoma does not follow this pattern: two of its five reading-B repeats (1 and 5) fall below their reading-A counterparts, and the spread under reading B is wider than under reading A rather than comparable to it. The uniform-upward-shift observation from VWW and CIFAR-10 does not generalize to all three datasets.

On CIFAR-10, the shift was large enough to move from a mixed outcome (3 of 5 below the paper's value) to a clean one (5 of 5 above it). On VWW, a comparable shift narrowed the gap without closing it (0 of 5 reach the paper's value under either protocol). On Melanoma, where reading A already had every repeat above the paper's value, reading B's different behavior actually introduces a below-paper outcome that was not present before.

Taken together, the three datasets do not support a single simple statement such as "reading B moves results closer to the paper" or "reading B increases variance." Each dataset's response to the same protocol change is different in both direction and magnitude. This points toward the protocol correction interacting with something dataset-specific (plausibly dataset size: Melanoma's training set, at 8,645 images after the 10% validation split, is far smaller than VWW's or CIFAR-10's, making its batch-count-per-epoch and gradient-noise characteristics under a 128-batch far more different from its own 16-batch run than is the case for the larger datasets) rather than acting as a uniform correction across any fixed-architecture check.

## 7. Caveats

- Five repeats per protocol per dataset is a modest sample; Melanoma's wider reading-B spread in particular should not be read as a precise estimate from five runs.
- All training was done on one machine, CPU only; no cross-machine or cross-environment comparison was made.
- Neither round controls random seeds; repeat-to-repeat variation within each protocol includes ordinary weight-initialization and data-shuffling noise.
- The hypothesis in Section 6 connecting Melanoma's different behavior to its smaller dataset size is offered as a plausible explanation, not established by this experiment; it was not tested directly.

## 8. Status

VWW, CIFAR-10, and Melanoma complete under reading B, five repeats each. CWRU followed reading B from the start in the first round and is not rerun here. This completes this line of work for all four datasets.

