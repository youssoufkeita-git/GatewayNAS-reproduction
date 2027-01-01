# Algorithm 3 stability study, step 3a: simulated selection with five scoring rules

Date of the run: 2 January 2027. Script: `scripts/step3a_selection_simulation.py`
(commit 6ec4635, committed before the measurement). Raw output: `results/step3a_output.txt`.
No training was done. The script reads the 50 search evaluations of step 2 (`results/step2_search.jsonl`,
Melanoma, 10 cells x 5 seeds) and the H0 full trainings (`docs/improvement-h0-search-criterion/results/h0_train.jsonl`,
3 trainings per cell, test accuracy). The H0 trainings were made before, and independently of, the step 2
searches.

## Question

If the official scoring rule is replaced by another one, is the selected cell more repeatable, and is it
better on the test set?

## Method

20,000 simulated searches. In each one, every cell gets one of its 5 observed evaluations (drawn
independently across cells), then a rule selects one cell. The 5 observed values of a cell are a small
sample, so the draws are not true repetitions. Ties on the rounded score are broken at random (the official
tie rule is not verified). Estimated regret = test accuracy of the best of the 10 studied cells minus test
accuracy of the selected cell. That reference is the best of the 10 cells, not of the whole grid.

Rules: R1 official score, 1 evaluation (baseline). R2 minimum validation loss, 1 evaluation. R3 official
score, mean of 3 evaluations (cost 3). R4 official score, mean of 5 (cost 5, one deterministic result, reported
only). R5 smallest cell among those within 0.0087 of the best R1 score (0.0087 is the step 2 noise).
Gate for step 3b, fixed before the run: a rule goes to 3b if it raises the share of the most frequent cell by
0.15 or lowers the mean regret by 0.003, compared with R1.

## Predictions written before the run, and their outcome

| # | Prediction | Outcome |
|---|------------|---------|
| P1 | R1: the most frequent cell is chosen in less than 50% of searches | True: (12,4) in 27.4% |
| P2 | R3 raises that share but stays below 70% | True: 46.0% |
| P3 | R2 does not raise that share by more than 0.10 | True: +0.016 |
| P4 | R1 mean regret below 0.01 | True: 0.0044 |
| P5 | R5 selects cells with fewer parameters and a regret at most 0.005 above R1 | True: 26,757 against 55,621 parameters; regret 0.0057 against 0.0044 |

## Reference: test accuracy of the 10 cells (mean and std of 3 H0 trainings)

| Cell | Params | Test mean | Std | Step 2 search mean |
|------|--------|-----------|-----|--------------------|
| (8,5) | 32,627 | 0.9173 | 0.0025 | 0.8882 |
| (10,4) | 33,229 | 0.9173 | 0.0032 | 0.8976 |
| (14,5) | 99,139 | 0.9167 | 0.0021 | 0.8958 |
| (4,4) | 5,491 | 0.9147 | 0.0084 | 0.8852 |
| (12,4) | 46,871 | 0.9130 | 0.0072 | 0.9008 |
| (16,4) | 82,762 | 0.9113 | 0.0074 | 0.8982 |
| (7,3) | 9,221 | 0.9110 | 0.0062 | 0.8878 |
| (8,3) | 11,756 | 0.9107 | 0.0059 | 0.8894 |
| (9,4) | 26,986 | 0.9097 | 0.0051 | 0.8996 |
| (11,5) | 62,798 | 0.9090 | 0.0095 | 0.8970 |

The 10 test means span 0.0083 (0.9090 to 0.9173). The std between trainings of one cell is 0.002 to 0.010,
and the std of a mean of 3 trainings is about 0.003. The regret can never exceed 0.0083 among these cells.
The Spearman correlation between the step 2 search mean and the test mean over the 10 cells is -0.20
(computed outside the script, from the two columns above; not a result of the script).

## Results (20,000 simulated searches)

| Rule | Cost | Most frequent cell | Share | Cells chosen | Estimated regret (mean, std over draws) | Within 0.005 of best | Mean params |
|------|------|--------------------|-------|--------------|------------------------------------------|----------------------|-------------|
| R1 official, 1 eval | 1 | (12,4) | 0.274 | 9 | 0.0044, 0.0030 | 0.584 | 55,621 |
| R2 min val loss, 1 eval | 1 | (12,4) | 0.290 | 10 | 0.0044, 0.0030 | 0.586 | 59,116 |
| R3 official, mean of 3 | 3 | (12,4) | 0.460 | 7 | 0.0049, 0.0024 | 0.608 | 51,001 |
| R4 official, mean of 5 | 5 | (12,4) | 1.000 (single result) | 1 | 0.0043 (single result) | not applicable | 46,871 |
| R5 smallest among equivalent | 1 | (9,4) | 0.349 | 9 | 0.0057, 0.0027 | 0.287 | 26,757 |

Gate against R1: R2 dropped (share +0.016, regret reduction 0.0000). R3 goes to 3b by the rule (share +0.186);
its regret is not lower (0.0049 against 0.0044). R5 dropped (share +0.075, regret reduction -0.0013).
The gate does not consider model size.

## What this establishes

- The choice of the official score is not repeatable (9 different cells, the most frequent one in 27% of
  searches), but on these 10 cells the wrong choices cost little: mean estimated regret 0.0044, and 58% of
  searches end within 0.005 of the best cell. This is the size of the test noise, so it is not shown to be a
  real loss of accuracy.
- Replacing the accuracy score by the validation loss changes nothing (same share, same regret), which
  matches step 1.
- Averaging 3 evaluations makes the choice more repeatable (27% to 46%) but does not improve the estimated
  regret (0.0049 against 0.0044) and costs 3 times more.
- Averaging 5 evaluations removes the seed noise and still selects (12,4), whose test accuracy is 0.0043
  below the best of the 10 cells. The remaining gap is not seed noise. It is either the difference between
  the search criterion and the final test accuracy, or the noise of the reference (standard error about
  0.003); these data cannot tell which.
- The search score and the test accuracy are not aligned on these cells: the cell with the best search mean,
  (12,4), is 5th on test, and (4,4), last on the search score, is 4th on test with 5,491 parameters, against
  46,871 for (12,4) and 99,139 for (14,5).
- Rule R5 halves the mean parameter count (26,757 against 55,621) for an estimated regret increase of
  0.0013, smaller than the reference noise.

## What this does not establish

- That the test accuracy differences between these cells are real: the spread is 0.0083 with a reference
  standard error of about 0.003 and a std between trainings up to 0.0095.
- Anything about the whole GatewayNAS grid or the path the algorithm follows: the 10 cells were chosen from
  step 1 and the reference is the best of those 10.
- The size of the effect on a dataset where accuracy depends more on the cell (Melanoma test accuracy is
  close to flat here).
- R5 as an improvement: its threshold was measured on the same data, and the gate as fixed before the run
  does not reward size.
- The official tie rule (ties were broken at random; 4.7% of R1 draws have a tie at the top).

## Next

Decision pending (see the conversation): by the pre-fixed gate only R3 is eligible for step 3b, but its
estimated regret shows no gain for triple the cost. The open alternatives are repeating steps 2 and 3a on a
second image dataset where accuracy varies more between cells, or stopping here and writing the result.
