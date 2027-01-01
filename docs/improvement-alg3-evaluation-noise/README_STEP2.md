# Algorithm 3 stability study, step 2: seed noise of the search score, cell by cell

Date of the run: 1 to 2 January 2027 (50.6 minutes). Script: `scripts/step2_seed_noise.py`
(commit 4480127, committed before the measurement). Raw data: `results/step2_search.jsonl`
(50 records). Analysis output: `results/step2_output.txt`.

The script replays the official search evaluation of one cell (Melanoma, QAT model, batch 16,
lr 1e-3, 3 epochs of 1 `fit` each, 30% validation, score = max val accuracy over the 3 epochs rounded
to 3 decimals), as in H0. A seed (python, numpy, TensorFlow) is fixed after the official datasets are
built and before the model is built, so it controls the weight initialisation and not the official
split or shuffling (seed 11).

## Question

How large is the noise of the official score between seeds, compared with the gap between the best
cells, and does a single evaluation rank the cells the same way from one seed to another?

## Design

10 cells x 5 seeds (0 to 4) = 50 evaluations: (7,3) (9,4) (10,4) (12,4) (16,4) (8,3) (8,5) (4,4)
(14,5) (11,5). The cells were chosen from the step 1 result (top of its ranking plus a few cells of
other sizes), so they cover the region where the choice matters, not a random sample of the grid.
Decision rule fixed in the plan before the run: negligible if sigma < gap/2 AND corr >= 0.8; worrying
if sigma > gap/2 OR corr < 0.5; intermediate otherwise. sigma = mean per-cell std of the official
score, gap = difference between the two best 5-seed means, corr = mean Spearman between seeds.

## Predictions written before the run, and their outcome

| # | Prediction | Outcome |
|---|------------|---------|
| P1 | sigma between 0.007 and 0.016 | True: 0.0087. The interval was centred on the 0.0113 (H0) and 0.0114 (step 1), so this is not an independent test |
| P2 | gap below 0.006 | True: 0.0012 |
| P3 | sigma > gap/2 | True: 0.0087 against 0.0006 |
| P4 | corr below 0.8 | True: 0.090 (minimum over the 10 seed pairs: -0.421) |
| P5 | at least 3 different cells are the best in at least one seed | True: 5 different winners in 5 seeds |

## Results

Official score per cell (mean and std over 5 seeds), ranked by mean:

| Rank | (k,c) | Params | Mean | Std | Min | Max |
|------|-------|--------|------|-----|-----|-----|
| 1 | (12,4) | 46871 | 0.9008 | 0.0077 | 0.890 | 0.911 |
| 2 | (9,4) | 26986 | 0.8996 | 0.0040 | 0.895 | 0.904 |
| 3 | (16,4) | 82762 | 0.8982 | 0.0068 | 0.887 | 0.905 |
| 4 | (10,4) | 33229 | 0.8976 | 0.0078 | 0.889 | 0.908 |
| 5 | (11,5) | 62798 | 0.8970 | 0.0089 | 0.887 | 0.909 |
| 6 | (14,5) | 99139 | 0.8958 | 0.0098 | 0.887 | 0.910 |
| 7 | (8,3) | 11756 | 0.8894 | 0.0169 | 0.862 | 0.906 |
| 8 | (8,5) | 32627 | 0.8882 | 0.0078 | 0.875 | 0.895 |
| 9 | (7,3) | 9221 | 0.8878 | 0.0095 | 0.873 | 0.899 |
| 10 | (4,4) | 5491 | 0.8852 | 0.0078 | 0.876 | 0.895 |

- sigma = 0.0087. Gap between the two best cells = 0.0012 (half gap 0.0006). corr = 0.090.
- Verdict by the rule fixed in advance: **WORRYING** (both conditions are met: sigma > gap/2 and
  corr < 0.5).
- Best cell in each seed (unrounded score): seed 0 (8,3), seed 1 (14,5), seed 2 (11,5), seed 3
  (10,4), seed 4 (12,4). Five seeds, five different winners. The winner of seed 0, (8,3), is 7th on the
  5-seed mean. No seed has a tie at the top after rounding.
- Data order: the fingerprint of the first 5 training batches is identical in the 50 runs (1 distinct
  value). With the official seed 11, the data order does not change from one run to the next. The noise
  measured here is therefore the noise of initialisation (plus any CPU non-determinism), which is also
  what the real, unseeded search is exposed to.
- Information only: the minimum val loss over the 3 epochs has a mean rank correlation between seeds of
  0.290, against 0.090 for the official score. With 10 cells and 5 seeds this is not a usable difference.

## What this establishes

- On Melanoma, among these 10 cells, the official score of one evaluation varies by about 0.009 (1 std)
  between seeds, while the whole spread of the 10 cell means is 0.0156, less than 2 std.
- The six best cells have means within 0.005 of each other (0.8958 to 0.9008). One evaluation cannot
  order them: the order changes from seed to seed.
- The verdict does not depend on the uncertainty of the gap. For sigma to fall below gap/2, the gap
  would have to exceed 0.017, more than the entire spread of the 10 cell means.
- Arithmetic only (assumes independent seeds, not measured): the std of a mean of 3 evaluations would
  be about 0.0050 and of 5 evaluations about 0.0039, still far above the half gap of 0.0006.

## What this does not establish

- That a wrong choice costs final accuracy. Nothing here measures the test accuracy of the chosen cell.
  In H0 the test std between trainings of the same cell was 0.0050.
- The rank correlation as a property of the whole grid. The 10 cells were chosen close to each other,
  which lowers it; the 0.645 of step 1 was measured on 20 cells with a larger spread and is not
  comparable.
- A difference between the loss and accuracy scores (0.290 against 0.090).
- Anything on other datasets, or on the path that the GatewayNAS search actually takes.
- A std from 5 values is itself uncertain by about 35%. The mean over 10 cells is steadier.

## Next

Step 3 (one change at a time, equal-budget comparison, mean and std over repeated searches). Given this
result, the success measure has to be decided before the run: repeatability of the chosen cell and
the test accuracy of the chosen cell across repeated searches (regret against the best cell), rather
than separating the two best cells, which even averaging cannot do here.
