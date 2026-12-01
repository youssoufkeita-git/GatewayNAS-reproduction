# H2 on Melanoma: does patience in the greedy search change the selected architecture?

Status: simulation result on one dataset (Melanoma), 5 measured repeats per cell. H2 is not supported as an improvement on this search space.

This is the third step of the improvement study (after the H0 diagnostic of the search criterion, tags `h0-pass1`, `h0-pass2`, `h0-cwru-pass1`). The question here is about the search rule, not the criterion.

## Hypothesis

The official GatewayNAS search (`search_process` in `GatewayNAS_official_copy.py`) grows k by doubling. As soon as one doubling round brings no improvement, `gamma` is set to 1 permanently and the search switches to refinement. A single noisy round can therefore stop the exploration of larger k for good.

H2 adds a patience P: the number of failed doubling rounds tolerated before switching to refinement. P = 0 is the official search. P = 1 tries `_k = 2 * _k` once more after a first failure. The idea is my own (not from the paper).

Protocol fixed before any measurement: P = 1 is the main hypothesis, P = 2 is a sensitivity analysis. P is never chosen by looking at test accuracy, which is only used afterwards to judge the selected cells.

## Design

1. `h2_run.py space`: builds the real search space with the official constraints (STM32L412KB: RAM 40960, flash 131072, MACC 2740000, input 32x32x3, val split 0.3). Result: 114 cells, k from 1 to 33 (c from 0 to 5 up to k = 14, then fewer c as k grows).
2. `h2_run.py table --reps 5`: measures every cell 5 times with the same worker as H0 (`h0_run.py worker-search`, 3 epochs, official score = best validation accuracy). 114 cells x 5 repeats = 570 measurements. 38 measurements already existed from H0 and were reused (same protocol). One extra record from H0 lies outside the space (k = 16, c = 4) and is ignored.
3. `h2_run.py simulate`: replays the search rules offline on 2000 simulated worlds. One world draws one measured score per cell, shared by all variants (paired comparison: the variants differ only by the decision rule). It reports the selection probabilities, the number of evaluations, the simulated search time (from the measured durations) and the final accuracy of the selected cell when full trainings exist (`h0_train.jsonl`, test accuracy and mean validation accuracy of the last 10 epochs).

Verification of the script: patience 0 gives the same decisions as the official loop on 300 random synthetic spaces (0 mismatches).

## Results

Noise of the search score between repeats of the same cell: mean std 0.0134, max 0.0911.

| patience | mean evaluations (min, max) | mean simulated search time |
|---|---|---|
| 0 (official) | 42.4 (12, 45) | 20.1 min |
| 1 | 44.0 (35, 46) | 20.7 min |
| 2 | 44.1 (35, 46) | 20.7 min |

Most selected cells (patience 0), probability and mean search score:

| cell (k, c) | probability | mean search score | final test acc (trainings) |
|---|---:|---:|---|
| 15, 4 | 0.200 | 0.904 | not trained |
| 12, 5 | 0.180 | 0.898 | not trained |
| 12, 4 | 0.087 | 0.900 | 0.9130 (3) |
| 8, 5 | 0.078 | 0.894 | 0.9173 (3) |
| 13, 4 | 0.066 | 0.901 | not trained |
| 10, 5 | 0.051 | 0.897 | not trained |
| 15, 3 | 0.037 | 0.895 | not trained |
| 9, 3 | 0.036 | 0.888 | 0.9053 (3) |

The distributions for patience 1 and 2 are the same to within 0.005 per cell.

Paired comparison against the official search:

- Probability that the selected cell is the same: 0.974 for patience 1 and for patience 2.
- Final accuracy (test), patience 1 minus official, in the worlds where both truths are known (25%): mean +0.0000, std 0.0001, share of worlds with a gain 0.004, share with a loss 0.000. Same result for the validation truth and for patience 2.

## Reading

1. Patience changes the selected architecture in only 2.6% of the simulated worlds. The cost is small (+1.6 evaluations, +0.6 min of simulated search time), and so is the effect.
2. The official search already selects cells on a plateau. The mean search score of the likely selections is between 0.888 and 0.904, and the three selected cells that have final trainings have test accuracies of 0.905 to 0.917.
3. Bound on the effect: the accuracy difference between two selections is zero when the same cell is chosen (97.4%). If the cells chosen in the other 2.6% differ by at most 0.05 in final accuracy (an assumption: the trained plateau cells span 0.012), the mean gain of patience is at most about 0.0013. This does not depend on the 8 untrained cells.
4. Probable mechanism (not tested): in this space, large k leaves few values of c (k = 16 has c up to 2, k = 32 has c = 0 only), and those cells score lower than the plateau at k = 7 to 15. A second doubling round therefore rarely finds an improvement, so tolerating one more failure rarely changes the result.
5. The search is cheap relative to its budget: about 20 simulated minutes against a time budget of 1,296,000 s (360 h). The budget is never binding here.

Conclusion: H2 (patience P = 1, and P = 2 as sensitivity) is not supported as an improvement on Melanoma. The greedy search is not the bottleneck. The selection spreads over about eight cells on the accuracy plateau, so the final accuracy is almost insensitive to which of them is picked.

## Limits

- One dataset, one search space. The CWRU space has a different shape and was not simulated.
- 5 draws per cell underestimate the tails of the noise (max std 0.0911 over only 5 draws). A world is built from these 570 measured values, so the simulation does not create noise that was not observed.
- Final trainings exist for 3 of the 11 cells selected with probability above 0.02 (12:4, 8:5, 9:3). The paired accuracy figures cover 25% of the worlds. The conclusion rests on the 97.4% identical selection and on the bound in point 3, not on the missing trainings.
- The simulation ignores the time budget (not binding with 360 h).
- Selection by the validation score of 3 epochs is itself noisy (see the H0 study). H2 only tests the search rule, not the criterion.

## Decision

The 8 untrained cells were not trained: the paired difference is zero by construction in 97.4% of the worlds, so the trainings would not change the conclusion. The command printed by `simulate` remains available if needed:

`python h0_run.py run --candidates 6:4,8:4,10:5,11:4,12:5,13:4,15:3,15:4 --search-reps 0 --train-reps 3 --out ../results/h2`

## Reproducibility

- Scripts: `scripts/h2_run.py` (commit `ff922a6`), `scripts/h0_run.py` (unchanged), `scripts/GatewayNAS_official_copy.py`. The binary `stm32tflm` (X-CUBE-AI 8.1.0) must be present in `scripts`, linked but not committed.
- Raw results: `results/h2/search_space.json`, `results/h2/h0_search.jsonl` (572 records), `results/h2/h0_train.jsonl` (copy of the H0 trainings), `results/h2/space.txt`, `results/h2/table.log`, `results/h2/simulate.txt`.
- Commands: `python h2_run.py space`, `python h2_run.py table --reps 5`, `python h2_run.py simulate --sims 2000 --seed 12345 --patiences 0 1 2 --top 8 --min-prob 0.02`.
- Duration: space about 30 min, table less than 10 h on one machine, simulate under 1 min.

## Next steps

- H3: consistent QAT and a controlled test of truncating versus rounding in the int8 conversion, one change per experiment.
- Optional: run the same simulation on the CWRU space.
- A second dataset for H0 with a larger test set.

## H2 on CWRU

Same protocol as on Melanoma, applied to the CWRU search space (STM32L412KB constraints: 20480 B RAM, 131072 B flash, 750000 MACC). The script was committed before any measurement.

- Search space: 128 (k, c) cells, exactly 5 search-score evaluations per cell.
- Simulation: 2000 paired worlds (one measured score per cell, shared by all variants).
- Patience P: number of failed doubling rounds tolerated before refinement. P = 0 is the official search, P = 1 the main hypothesis, P = 2 a sensitivity check. P was never chosen from test accuracy.
- Final-accuracy truths: 3 trainings per cell (float 500 epochs, then the official integer quantization). (8, 5) and (9, 4) were trained for this study; the other trained cells come from the H0 CWRU study. Cell (1, 5) has no truth.

Results (results/h2_cwru/simulate.txt):

| | P = 0 (official) | P = 1 | P = 2 |
|---|---|---|---|
| Mean evaluations | 52.6 | 55.9 | 56.0 |
| Mean simulated search time | 41.2 min | 43.0 min | 43.1 min |
| Most selected cell | (9, 5) 47.6 % | (9, 5) 54.3 % | (9, 5) 54.3 % |
| Second | (8, 5) 34.3 % | (8, 5) 40.2 % | (8, 5) 40.2 % |
| Expected test accuracy, float | 0.9844 | 0.9860 | 0.9860 |
| Expected test accuracy, int8 truncated | 0.8669 | 0.8736 | 0.8736 |

Paired comparison, P = 1 minus official (97 % of worlds with both truths known): the same cell is selected in 87.0 % of worlds. Test float accuracy +0.0016 (std 0.0055, gain in 9.3 % of worlds, loss in 0.6 %). Test int8 truncated accuracy +0.0066 (std 0.0252, gain in 9.0 %, loss in 0.9 %).

Reading: H2 is not supported as an improvement on CWRU. The mean gain in float accuracy (0.16 point) is far below the noise between final trainings (std 0.0172). The direction is slightly positive but the size is negligible. Together with Melanoma, the greedy search is not the bottleneck. Note that for the cell chosen by the official search, the expected int8 accuracy with truncation (0.867) is about 12 points below float (0.984), which is the subject of the next study.

Limits: one search space; 5 measurements per cell; truths trained for 8 cells only; test set of 240 images; final validation of 95 samples; float accuracy close to its ceiling. The Spearman table in results/h2_cwru/h0_spearman.csv is not used for this conclusion.
