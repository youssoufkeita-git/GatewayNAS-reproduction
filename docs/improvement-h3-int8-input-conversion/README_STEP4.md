# H3, step 4: does the float network lose accuracy when the test windows are the last windows of each recording?

Retraining with one change, the train/test split. No change to the method or to the official code. Follows step 3 (`README_STEP3.md`), where a Gaussian naive Bayes on two window statistics (mean, standard deviation) fell from 0.9625 on the random split to 0.8917 on a chronological split.

## Question

Does the network behave like the naive Bayes, that is, does it lose accuracy when it is tested on the last windows of each recording after being trained on the first ones?

## Protocol

- Script `scripts/h3_chrono_train.py`, committed before the measurement (b8c5810).
- Chronological split built with the functions of `src/prepare_cwru.py`: for each class, the first 95 windows in time order are the train set and the last 24 the test set (950 and 240 windows, as in the random split). Same shuffling calls (seed 42), so only the choice of windows changes. Min-max normalization from the train windows only, test windows not clipped (test range after normalization 0.0301 to 0.9650). The data are written outside the repository (`datasets/CWRU_chrono`).
- Everything else as in steps 1 and 2: cell (9, 5), float model, 500 epochs, batch 128, learning rate 1e-2, best validation epoch (strict >), seeds 100, 101, 102, same `make_g` (CWRU Run 6 configuration). The script refuses to train if `make_g` did not load the chronological data. Float only, no int8 conversion.
- Predictions fixed before the measurement. Reference: float accuracy on the random split 0.9694 (0.9667, 0.9625, 0.9792; spread between models 0.0071). P1: mean chronological accuracy of 0.92 or less (the network is as sensitive to the position in time as the naive Bayes). P2: 0.95 or more (it is not). Between: mixed. P3 (only if P1 holds): classes 6, 2 and 8, the largest drifts of step 3, hold more than half of the errors.

## Results (`results/analysis_chrono.txt`)

| Split | Float accuracy, mean +- std over 3 models | Per model |
|---|---|---|
| Random (step 1) | 0.9694 +- 0.0071 | 0.9667 0.9625 0.9792 |
| Chronological (step 4) | 0.9847 +- 0.0086 | 0.9958 0.9750 0.9833 |

Train accuracy on the chronological train windows 0.9989 +- 0.0015 (1.0000, 0.9968, 1.0000). Best validation accuracy 1.0000 for the three models, reached at epochs 117, 105 and 196. For reference, naive Bayes on mean and standard deviation: random 0.9625, chronological 0.8917.

Per-class accuracy on the chronological test set, mean over the 3 models: classes 0, 1, 2, 3, 5, 7, 8 at 1.000; class 4 (Ball_0.007) 0.931 (1.000, 0.833, 0.958); class 6 (Ball_0.021) 0.931 (0.958, 0.958, 0.875); class 9 (OR_0.007_at12) 0.986. Errors: 11 over the 3 models (720 test predictions); the most frequent confusion is class 4 predicted as class 6 (5 times); classes 6, 2 and 8 hold 5 of the 11 errors.

## Reading

- By the rule fixed in advance, P2 holds: the mean chronological accuracy, 0.9847, is above 0.95. The network does not lose accuracy when it is tested on the last windows of each recording, whereas the naive Bayes lost 7 points. P3 does not apply, because it was conditional on P1.
- The network therefore uses information that the two window statistics do not carry, and this information is stable over the recording. The drop of the naive Bayes in step 3 does not transfer to the network.
- The chronological accuracy is 1.5 points above the random-split accuracy (per seed: +2.9, +1.3, +0.4 points). The test windows are not the same in the two splits, so the comparison is not paired, and the difference is about twice the spread between models. It is not read as an improvement.
- The few errors fall on two ball-fault classes (4 and 6, different fault sizes) and are mostly confusions between them. This is a description of 11 errors, not a tested explanation.
- This result does not show that the network generalizes to a new machine or a new load. Train and test windows still come from the same 10 recordings (one per class), and the network may recognise a recording by other features (spectral shape, sensor noise). The identity of the recording remains a possible shortcut; it does not come from the closeness in time of the windows.

## Not tested

A split by recording or by load condition (other CWRU files for the same faults), the only test that removes the identity of the recording; which features the network uses; the int8 models on this split; other cells and datasets.

## Limits

One dataset, one recording per class, 3 models, 24 test windows per class, TensorFlow 2.15.0. The validation windows are still drawn by `make_g` from the train windows (as in steps 1 and 2), so they are neighbours in time of the train windows; the validation accuracy reached 1.0000 for every model, so the selected epoch is the first epoch at which it reached 1.0000 and carries little information. Not changed here, to keep a single change. No gap between the last train window and the first test window of a class.

## Reproduce

`python h3_chrono_train.py build` from `<active>/datasets/CWRU` (relative paths of `prepare_cwru.py`), then from `scripts/`: `python h3_chrono_train.py run --reps 3` and `python h3_chrono_train.py analyze`. Runtime: about 2 minutes per model.

## Files

- `scripts/h3_chrono_train.py`
- `results/h3_chrono.jsonl`: one record per model, with every prediction and the true labels
- `results/h3_chrono_manifest.json`: counts and normalization range of the chronological data
- `results/analysis_chrono.txt`: output of the analysis command
