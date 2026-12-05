# H3, step 2: how much does the CWRU model depend on the mean level of its input?

Diagnosis only: no change to the method, no change to the official code. Follows step 1 (`README.md`), which showed that the int8 loss comes from truncating the input (an average bias of -0.5 input level).

## Question

In step 1 a float model shifted by -0.5 level lost 16 points, shifted by +0.5 level it lost nothing, and the loss varied from 1.7 to 27 points between models. This step asks whether the model relies on the mean level (DC component) of each window, and what the data allow without any model.

## Protocol

- Same cell (9, 5), same data and Run 6 configuration, same 3 seeds (100, 101, 102) and recipe as step 1 (float, 500 epochs). The three float accuracies are identical to step 1 (0.9667, 0.9625, 0.9792), so the models are the same.
- No TFLite conversion: float models only. 1 level = 1/255.
- Per model: accuracy for input shifts from -4 to +4 levels, overall and per class; the window mean replaced by the mean of the training window means (`dc_removed`), exchanged with that of a random test window of any class (`swap_any`, 5 permutations) or of the same class (`swap_same`, 5 permutations).
- Without any model: per class, mean and spread of the window means and of the window standard deviations; Gaussian naive Bayes (train windows to test windows) that sees only the window mean, only the window standard deviation, or both.
- Every prediction is stored. Script and predictions written and committed before the measurement: `scripts/h3_shift_sensitivity.py`.

Predictions fixed before the measurement. A: the model uses the mean level, so `swap_any` falls below 0.80, `swap_same` stays within 0.02 of the exact-input accuracy, `dc_removed` falls below 0.80, and the loss under shifts is concentrated in a few classes. B: the model does not use it, so the three replacements stay within 0.02 of the exact-input accuracy.

## Results (mean +- standard deviation over 3 models; `results/analysis_shift.txt`)

Accuracy as a function of the input shift (per model: rep 0, rep 1, rep 2):

| Shift (levels) | -4 | -3 | -2 | -1.5 | -1 | -0.5 | 0 | +0.5 | +1 | +1.5 | +2 | +3 | +4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy | 0.281 | 0.308 | 0.383 | 0.494 | 0.606 | 0.808 | 0.969 | 0.967 | 0.736 | 0.535 | 0.461 | 0.414 | 0.361 |

At -0.5: 0.7375, 0.7833, 0.9042. At 0: 0.9667, 0.9625, 0.9792. At +0.5: 0.9583, 0.9583, 0.9833. At +1: 0.7000, 0.6208, 0.8875.

Window mean replaced:

| Replacement | Accuracy | Per model |
|---|---|---|
| none (exact input) | 0.9694 +- 0.0071 | 0.9667 0.9625 0.9792 |
| `swap_same` | 0.9714 +- 0.0031 | 0.9675 0.9717 0.9750 |
| `swap_any` | 0.8453 +- 0.0294 | 0.8408 0.8117 0.8833 |
| `dc_removed` | 0.8819 +- 0.0079 | 0.8875 0.8708 0.8875 |

Per-class accuracy, mean over the 3 models:

| Class | exact | shift -0.5 | shift +0.5 | shift -2 | shift +2 | `dc_removed` |
|---|---|---|---|---|---|---|
| 0 | 1.000 | 0.764 | 1.000 | 0.014 | 0.000 | 1.000 |
| 1 | 1.000 | 1.000 | 1.000 | 0.236 | 0.667 | 1.000 |
| 2 | 0.764 | 0.111 | 1.000 | 0.000 | 1.000 | 0.000 |
| 3 | 1.000 | 0.958 | 1.000 | 0.361 | 1.000 | 1.000 |
| 4 | 1.000 | 0.431 | 0.917 | 0.014 | 0.000 | 1.000 |
| 5 | 1.000 | 1.000 | 0.917 | 0.542 | 0.000 | 0.958 |
| 6 | 0.958 | 0.944 | 1.000 | 1.000 | 0.083 | 0.903 |
| 7 | 1.000 | 1.000 | 1.000 | 0.722 | 1.000 | 1.000 |
| 8 | 0.986 | 0.958 | 1.000 | 0.639 | 0.861 | 0.958 |
| 9 | 0.986 | 0.917 | 0.833 | 0.306 | 0.000 | 1.000 |

Windows whose predicted class changes at -0.5 level: 56, 45 and 18 (one count per model, out of 240); 6 windows change in all three models.

Window statistics per class (train and test agree; test values shown as mean of the window means, spread, mean window standard deviation): class 0: 0.4736, 0.0002, 0.0100; class 1: 0.4739, 0.0002, 0.0416; class 2: 0.4776, 0.0007, 0.0265; class 3: 0.4740, 0.0004, 0.0721; class 4: 0.4738, 0.0002, 0.0198; class 5: 0.4725, 0.0001, 0.0200; class 6: 0.4748, 0.0016, 0.0175; class 7: 0.4728, 0.0003, 0.1053; class 8: 0.4756, 0.0005, 0.0937; class 9: 0.4734, 0.0002, 0.0343. 24 test windows per class.

Gaussian naive Bayes, train windows to test windows (chance 0.10): window mean only 0.5875; window standard deviation only 0.6792; both 0.9625. The trained network reaches 0.9694.

## Reading

- The accuracy depends on the input level at a scale of one input level (0.0039): a shift of +1 level costs 23 points and a shift of -1 level costs 36 points on average, and +-4 levels leave 28 to 36 %.
- The curve looks roughly symmetric around +0.25 level rather than around 0 (0.808 at -0.5 and 0.736 at +1, both at a distance of 0.75 from +0.25). This would explain why -0.5 costs 16 points and +0.5 costs 0.3 point without a real asymmetry. The grid is 0.5 level, so this needs a finer grid to be confirmed.
- Replacing the window mean by that of a window of the same class changes nothing (0.9714). Replacing it by that of any window costs 12.4 points and removing it costs 8.8 points. Prediction A is only partly supported: the same-class result and the concentration in a few classes were predicted, but the two losses are smaller than the 0.80 threshold written in advance. Prediction B is not supported.
- The dependence is concentrated. About 7.6 of the 8.8 points lost with `dc_removed` come from class 2 (0.764 to 0.000), the class whose mean level is the most distinct (0.4776, the others between 0.4725 and 0.4756). Replacing the mean by the global mean is itself a shift of about -0.95 level for class 2 and +0.4 level for class 5, so the shift sensitivity and the use of the mean level are the same observation here.
- The class information in the mean level is below the size of one input level: the class means differ by at most 0.0053 (about 1.4 levels) and the spread of the window means inside a class is 0.0001 to 0.0016 (about 0.03 to 0.4 level). Truncation shifts every mean by -0.5 level; rounding does not (input bias -0.0001 in step 1), consistent with the rounding errors averaging out over the 512 samples of a window.
- Two numbers per window (mean and standard deviation) give 0.9625 with a naive Bayes classifier, close to the network (0.9694). This does not show what the network uses, but it shows that this test set can be solved without the fault signature. The class means of the training and test windows agree to four decimals, which suggests that the windows come from the same recordings; this was not checked in `prepare_cwru.py`.
- The fragility is mostly model specific: 56, 45 and 18 windows change at -0.5 level, and only 6 change in every model.
- Class 4 is hit by -0.5 level (1.000 to 0.431) although `dc_removed` leaves it intact (1.000). Its mean (0.4738) is about 0.33 level above that of class 5 (0.4725) and both have a similar window standard deviation (0.0198 and 0.0200). A possible cause is that the shift moves class 4 windows into the region of class 5. Not tested; the predictions are stored for that.

## Not tested

A finer shift grid around 0; the confusion matrix of the windows that change; whether the network uses the window standard deviation; how the train/test split is built and whether a split by recording changes the result; other cells and datasets; a model trained without the window mean (the natural single change for a next step).

## Limits

One cell, three models, one dataset, 240 test windows (24 per class), one TensorFlow version (2.15.0). The interpretation of the curve and of class 4 is a hypothesis.

## Reproduce

From `scripts/` in the `gatewaynas` environment: `python h3_shift_sensitivity.py run --k 9 --c 5 --reps 3`, then `python h3_shift_sensitivity.py analyze`. Runtime: about 5 minutes per model.

## Files

- `scripts/h3_shift_sensitivity.py`
- `results/h3_shift.jsonl`: one record per model (accuracies, per-class accuracies, every prediction)
- `results/h3_dc_stats.json`: window statistics per class, naive Bayes accuracies, true test labels
- `results/analysis_shift.txt`: output of the analysis command
