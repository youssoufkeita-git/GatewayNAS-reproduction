# H3, step 3: do the window statistics of the CWRU data keep their class information through time?

Data analysis only: no model is trained, nothing in the method or the official code is changed. Follows step 2 (`README_STEP2.md`), which found that two numbers per window (mean and standard deviation) give a Gaussian naive Bayes accuracy of 0.9625 on the CWRU test set, close to the network (0.9694).

## What the data preparation does

`src/prepare_cwru.py` uses one recording per class (one .mat file at 0 HP; Normal is file 97, resampled from 48 kHz to 12 kHz). Each recording is cut into 119 non-overlapping windows of 512 samples in time order, then the windows of each class are split 80/20 at random (seed 42): 95 train and 24 test windows per class. The split ratio is an assumption of this reproduction (the header of the file says the paper does not specify it). Train and test windows therefore come from the same 10 recordings; no sample is shared, but the test set contains no new recording.

## Question

Is the 0.9625 of the naive Bayes due to windows that are close in time (slow drift inside a recording), or do the statistics keep their class information through the whole recording?

## Protocol

- Script `scripts/h3_block_split.py`, committed before the measurement (ff8ae7e). It rebuilds the windows with the functions of `prepare_cwru.py`.
- Check: the random split of `prepare_cwru.py` is reproduced; the naive Bayes accuracies must match step 2, and the rebuilt test windows must equal the saved `x_test.npy`.
- Chronological split (extrapolation, the strict test): for each class, the first 95 windows in time order are the train set and the last 24 the test set (950 and 240 windows, as in the random split). Min-max normalization from the train windows only.
- Block cross-validation (interpolation, a more lenient test, reported separately): each class is cut into 5 contiguous blocks; each block is the test set once. Except for the first and the last block, train windows lie on both sides of the test windows.
- Naive Bayes on the window mean only, the window standard deviation only, and both. Drift of the window mean per class (in input levels, 1 level = 1/255).

Decision rule fixed before the measurement, read separately for each of the two splits and, if they disagree, the chronological one first: accuracy with both statistics at least 0.85 means the statistics keep their class information through time (the random-split score is not mainly due to neighbouring windows); below 0.70 means a large part of it came from windows close in time; in between is a mixed result.

## Results

The check passes: the random split gives mean only 0.5875, std only 0.6792, both 0.9625 (identical to step 2) and the rebuilt test windows equal the saved `x_test.npy`.

| Split | Mean only | Std only | Both |
|---|---|---|---|
| Random (as in the data preparation) | 0.5875 | 0.6792 | 0.9625 |
| Chronological (train first 95, test last 24) | 0.3458 | 0.7042 | 0.8917 |
| Block cross-validation, mean over 5 folds | 0.4912 +- 0.1001 | 0.6834 +- 0.0250 | 0.9484 +- 0.0273 |

Block cross-validation per fold (test block 0 to 4): mean only 0.4042, 0.5792, 0.5542, 0.5792, 0.3391; both 0.9292, 0.9625, 0.9708, 0.9750, 0.9043. The two end blocks, which are the closest to an extrapolation, are the lowest.

Chronological split, mean level of the test windows minus that of the train windows, per class, in levels: Normal +0.04, IR_0.007 -0.02, IR_0.014 -0.25, IR_0.021 -0.16, Ball_0.007 -0.07, Ball_0.014 -0.01, Ball_0.021 +0.53, OR_0.007_at3 -0.03, OR_0.007_at6 -0.19, OR_0.007_at12 -0.07.

Drift of the window mean inside each recording, slope in levels per 100 windows (standard deviation of the window means in levels): Normal +0.03 (0.05), IR_0.007 -0.04 (0.04), IR_0.014 -0.49 (0.17), IR_0.021 -0.24 (0.11), Ball_0.007 -0.11 (0.04), Ball_0.014 -0.01 (0.02), Ball_0.021 +1.00 (0.51), OR_0.007_at3 -0.01 (0.07), OR_0.007_at6 -0.39 (0.15), OR_0.007_at12 -0.13 (0.05).

## Reading

- By the decision rule, both splits are at or above 0.85 (0.8917 chronological, 0.9484 block cross-validation): the two statistics keep their class information through time, and the random-split score is not mainly due to neighbouring windows.
- The score does drop when the test windows are the last ones: 0.9625 to 0.8917 for both statistics, 0.5875 to 0.3458 for the mean alone, while the standard deviation alone does not drop (0.6792 to 0.7042). The part of the identification that depends on time proximity is the mean level, not the standard deviation.
- The window mean drifts inside most recordings by less than 0.5 level over the whole recording, but the class means differ by only a fraction of a level to 1.4 levels (step 2), so a drift of 0.2 to 0.5 level is enough to move windows between classes. Ball_0.021 is the largest case (+1.00 level per 100 windows, +0.53 level between train and test).
- The block cross-validation, read alone, would have hidden this: the interior blocks are interpolated (0.96 to 0.975), the two end blocks are not (0.9292 and 0.9043). This is why the two analyses are reported separately.

## Not tested

Whether the network behaves like the naive Bayes on the chronological split (it would need a retraining on that split; the natural next step, one change); a split by condition (other loads, other recordings of the same fault), which would remove the identity of the recording; the cause of the drift (sensor, temperature, load, resampling); the physical meaning of the window standard deviation (vibration amplitude of the fault or property of the recording).

## Limits

One dataset, one recording per class, 24 test windows per class (23 in the last block of the cross-validation), a naive Bayes with two features instead of the network, adjacent windows at a block boundary are neighbours in time and are not purged.

## Reproduce

`prepare_cwru.py` uses relative paths, so run from the dataset folder: `cd <active>/datasets/CWRU` then `python <repo>/docs/improvement-h3-int8-input-conversion/scripts/h3_block_split.py`. Runtime: a few seconds, no training.

## Files

- `scripts/h3_block_split.py`
- `results/h3_block_split.json`: all accuracies, folds and drift
- `results/h3_block_split_report.txt`: output of the script
