# Algorithm 3 stability study, step 1: loss versus accuracy score, read from the H0 logs

Date of the run: 1 January 2027. Script: `scripts/step1_h0_logs_loss_vs_accuracy.py`
(commit 5e5fddc, committed before the measurement). Raw output:
`results/step1_output.txt`. No training was done: the script only reads
`docs/improvement-h0-search-criterion/results/h0_search.jsonl` (Melanoma, 20 hand-picked cells,
2 replays of the 3-epoch search evaluation each) and `h0_train.jsonl` (full trainings, used only as
the test reference).

## Question

Does a loss-based score choose another cell than the official accuracy score, and how large is the
replay noise of each score compared with the gaps between the best cells?

## Predictions written before the run, and their outcome

| # | Prediction | Outcome |
|---|------------|---------|
| P1 | Mean per-cell std of the official score between the two replays is between 0.008 and 0.015 | True: 0.0114. The interval was centred on the 0.0113 already reported in H0, so this is not an independent test |
| P2 | At least 3 cells within one std of the best official score | True: 10 cells within 1 std, 4 within 0.5 std |
| P3 | The loss score chooses a different cell than the official score in at least one replay | True: rep 0 gives (7,3) for accuracy and (16,4) for minimum loss; rep 1 gives (9,4) and (10,4) |
| P4 | The loss score is not more stable than the official score by more than 0.05 in rank correlation between replays | True: 0.615 (minimum loss) and 0.496 (loss at the best-accuracy epoch) against 0.645 for the official score |

## Results (20 cells, 2 replays)

Stability between the two replays:

| Score | Mean std | Spearman rep 0 vs rep 1 |
|-------|----------|-------------------------|
| Official (max val accuracy over 3 epochs) | 0.0114 | 0.645 |
| Val accuracy at epoch 3 | 0.0379 | 0.189 |
| Minimum val loss | 0.0245 | 0.615 |
| Val loss at the best-accuracy epoch | 0.0285 | 0.496 |
| Val loss at epoch 3 | 0.0602 | 0.024 |

Selection (global argmax over the 20 cells). Official score: (7,3) in rep 0, (9,4) in rep 1,
(12,4) on the mean of both. Minimum loss: (16,4), (10,4), (10,4). A different cell is a difference of
selection, not an improvement.

Gaps on the official score (mean of replays): best (12,4) 0.8981, then (9,4) 0.8974,
(10,4) 0.8969, (7,3) 0.8931, (9,3) 0.8921. Gaps from the best: 0.0007, 0.0012, 0.0050, 0.0061,
all below the mean replay std of 0.0114.

Reference to the full trainings (Spearman with the mean test accuracy, 20 cells): official 0.551,
accuracy at epoch 3 0.533, minimum loss 0.637, loss at the best-accuracy epoch 0.657, loss at
epoch 3 0.579. The first two match the H0 report. Link with size (Spearman with parameters): official 0.692,
minimum loss 0.776. H0 found 0.676 for the parameter count alone, so the loss scores do not beat a
"take the biggest model" rule.

## What this establishes

- On these logs the replay noise of the official score (0.0114) is larger than the gap between the
  best cell and the next three cells.
- The cell with the highest official score is not the same in the two replays.
- Switching to a loss score does not make the ranking more stable, and it does not change the
  picture of "many cells are indistinguishable".
- Using only the epoch-3 value is much less stable than the maximum over the 3 epochs.

## What this does not establish

- The size of the noise with more than two replays (a std computed on two values is imprecise).
- What the GatewayNAS search path would choose: the argmax over 20 hand-picked cells is not the
  path of the algorithm.
- Anything on other datasets.
- A difference between 0.551 and 0.657 in correlation with the test: with 20 cells and a test std
  of about 0.005 between trainings, it cannot be told apart from sampling noise.
- How the official code rounds and compares the score (to be checked in the official file).

## Next

Step 2: noise measured with 5 seeds on about 10 cells, with decision rules fixed before the run.
