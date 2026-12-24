# H3 synthesis: the int8 accuracy loss on CWRU, and what the CWRU benchmark of this reproduction measures

Synthesis of the five steps of H3 (`README.md`, `README_STEP2.md`, `README_STEP3.md`, `README_STEP4.md`, `README_STEP5.md`). It adds no measurement. Every number comes from those five READMEs and from the files in `results/`.

## Starting point

- Observation in the CWRU runs of this reproduction: after full-integer post-training quantization, accuracy on the test set is 80 to 89 % against 99 % and more for the float model.
- Question from the supervisor: is this loss normal "considering you rounded it to int8"?
- Initial hypothesis H3: the search uses quantization-aware training while the final training is float followed by post-training quantization; making the regime consistent could remove the loss. This hypothesis was not tested. The four steps below went to the cause of the loss first.

## The five steps

| Step | Question | Single change | Main result | Commits (script before measurement, results, tag) |
|---|---|---|---|---|
| 1 | Where does the int8 loss come from? | Input conversion variants of the official test routine (truncation, rounding, clipping) on the same trained models | The loss comes from truncating the input to uint8, not from the int8 network | f2b76c9, e9ed967, `h3-step1-int8-input` |
| 2 | How much does the float model depend on the input level? | Shifts and replacements of the window mean (float models only) | Accuracy depends on the input level at the scale of one input level (1/255) | abf0761, ea39c4a, `h3-step2-shift` |
| 3 | Do the window statistics keep their class information through time? | Chronological and block splits, naive Bayes on window mean and standard deviation (no training) | Train and test come from the same 10 recordings; the statistics keep their class information through time, the mean level less than the standard deviation | ff8ae7e, f270bdb, `h3-step3-time-split` |
| 4 | Does the float network lose accuracy on the last windows of each recording? | Chronological split instead of the random split (retraining, 3 seeds) | No loss: 0.9847 against 0.9694 on the random split | b8c5810, 8536d42, `h3-step4-chrono-train` |
| 5 | Does the NUCLEO-F401RE reproduce the PC result for each input conversion, and which conversion does the ST tool apply to a float input? | Same models and same uint8 inputs run on the board (validation mode) instead of the PC interpreter | The board gives the same number of correct windows as the PC in the 12 uint8 cases (0 window of difference); a float input gives the rounded result | b75c035, e810cf3, f52dea2 to bcfa339 (no tag) |

Cell (9, 5), CWRU, 3 models (seeds 100, 101, 102), float 500 epochs, TensorFlow 2.15.0 in all steps. Step 5 runs the same three models (retrained with the step 1 code, same accuracies) on the board with X-CUBE-AI 8.1.0.

## What is established

1. **The int8 loss on CWRU is an input-conversion artefact of the test routine.** The official routine divides the input by the input scale, adds the zero point and casts to uint8, which truncates. On 3 models: float 0.9694, truncated int8 0.8181 (loss of 15.1 points, from 1.7 to 27.1 depending on the model), rounded int8 0.9667 (loss of 0.3 point). Clipping does not matter (1 test window out of 240 is out of range). The float model fed with the truncated input falls to the same level (0.8125). A shift of -0.5 level on the float input reproduces the loss (0.8111); +0.5 level does not (0.9722). The loss caused by quantization itself is about 0.3 point.
2. **The float model is sensitive to the input level at the scale of one input level.** A shift of +1 level costs 23 points and -1 level costs 36 points on average; the accuracy curve looks centred near +0.25 level (grid of 0.5 level, to confirm). Replacing the window mean by that of a window of the same class changes nothing (0.9714); by that of any window it costs 12.4 points; removing it costs 8.8 points, 7.6 of which come from class 2.
3. **In the data of this reproduction, train and test come from the same 10 recordings.** `src/prepare_cwru.py` uses one recording per class (0 HP), cuts it into 119 non-overlapping windows of 512 samples in time order and splits the windows of each class at random (95 train, 24 test). The 80/20 ratio is an assumption of the reproduction; the paper does not give it.
4. **Two numbers per window are enough for a naive Bayes to reach 0.9625 on this split.** On the chronological split it reaches 0.8917, and the drop comes from the window mean (0.5875 to 0.3458 for the mean alone), not from the standard deviation (0.6792 to 0.7042). The window mean drifts inside most recordings by less than 0.5 level, and the class means differ by a fraction of a level to 1.4 levels.
5. **The float network does not lose accuracy when it is tested on the last windows of each recording.** 0.9847 +- 0.0086 on the chronological split, against 0.9694 +- 0.0071 on the random split. The difference of +1.5 point is not read as an improvement (different test windows, about twice the spread between models).

6. **The NUCLEO-F401RE reproduces the PC result exactly, and the ST validation tool rounds a float input.** Same 3 models and same uint8 inputs, X-CUBE-AI 8.1.0 in validation mode over the serial link: the board gives the same number of correct windows as the PC TFLite interpreter in the 12 uint8 cases (0 window of difference). Over the three models, truncated 589/720 = 0.8181 and rounded 696/720 = 0.9667, the step 1 values. A float input gives the rounded result (0 window from the rounded pair, 62, 40 and 5 windows from the truncated pair), so the tool does not apply the truncation of the official test routine. The class agreement between the board and the reference model of the tool (X-cross) is 100 % in the 15 runs. The model uses 56.14 KiB of flash and 16.63 KiB of RAM and runs in 32.21 ms per inference at 84 MHz.

## What is not established

- That the network generalizes to a new machine, a new load or a new recording. Train and test windows still come from the same recordings in all four steps, and the network may recognise a recording by features other than the two statistics (spectral shape, sensor noise). Only a split by recording or by load condition (other CWRU files for the same faults) removes this possibility.
- That the window statistics are a fingerprint of the recording rather than a physical signature of the fault. A class is a single recording here, so the two cannot be separated with these data.
- Which features the network uses, and whether it relies on the window mean in the unaltered data beyond being sensitive to its level (step 2 shows the sensitivity, not the use).
- That the truncation artefact exists on the other datasets (image datasets have integer inputs; not checked).
- The effect of the artefact on the conclusions of H0 and H2 beyond the reservation already written in the journal. The "truncated int8" columns of those studies contain it.
- The original hypothesis H3 (consistent quantization-aware training between search and final training).
- The behaviour of a deployed firmware with its own sensor-to-integer conversion. Step 5 tests the validation mode of the ST tool only.
- The cause of the drift of the window mean inside the recordings (sensor, temperature, load, resampling).

## Statements that can be defended in the thesis

- "On CWRU, most of the accuracy loss after full-integer quantization in the official test routine comes from truncating the input to uint8; with rounding, the loss is about 0.3 point (one cell, three models)."
- "The float model is sensitive to the input level at the scale of one input level; the sensitivity depends on the model (loss from 1.7 to 27.1 points for the same -0.5 level shift)."
- "In this reproduction every CWRU class is a single recording and the windows are split at random; train and test windows therefore come from the same recordings, and the reported accuracies measure the recognition of known recordings, not generalization to new machines or loads."
- "On the same data, a naive Bayes classifier on the mean and standard deviation of each window reaches 0.9625, so the benchmark is solvable with very simple statistics."
- "The float network keeps a high accuracy (0.9847) when tested on the last windows of each recording after training on the first ones."
- "On the NUCLEO-F401RE, in the validation mode of X-CUBE-AI 8.1.0, the model gives the same number of correct windows as the PC interpreter for each of the four input conversions (3 models, 0 window of difference); the ST tool rounds a float input."

## Statements to avoid

- That quantization costs 15 points on CWRU (it is the truncation of the test routine).
- That the network generalizes, or that GatewayNAS accuracies on CWRU show detection of faults on new machines.
- That the window statistics "identify the recording" or are a "fingerprint" (not demonstrated).
- That the +1.5 point of step 4 is a gain.
- Any conclusion on image datasets or on a deployed firmware.
- That the board predictions are identical window by window to the saved PC predictions (the board predictions were not exported; the class agreement was measured against the reference model of the tool).

## Limits common to the four steps

One cell, three models, one dataset, one recording per class, 240 test windows (24 per class), one TensorFlow version. The validation windows are drawn by `make_g` from the train windows, so they are neighbours of the train windows; in step 4 the validation accuracy reached 1.0000 for every model. The naive Bayes uses two features and is not the network. Step 5 adds: one board, one version of the tool (X-CUBE-AI 8.1.0), validation mode only (the PC sends the inputs, there is no firmware with its own conversion), and class agreement measured against the reference model of the tool, not against the saved PC predictions.

## Method

Each measurement had its script committed before the run, with the predictions written in the file header. Results were read against those predictions. One tag was pushed on the wrong commit (`h3-step2-shift` on the script commit) and was recreated on the results commit; wording on the window statistics was softened after review (commit f5c61c0). No measurement was changed after the fact. In step 5 the PowerShell script was fixed (serial port selected by name) before any counted measurement, and the rule of prediction P2 was amended before the first board run; both are documented in `README_STEP5.md`.

## Open options for the next experiment

1. Split by load condition: train on one load of the same faults, test on another (needs the CWRU files of the other loads; this is the only test that removes the identity of the recording).
2. Consistent quantization-aware training between search and final training (the original H3 hypothesis).
3. Rounding in a deployed firmware on the NUCLEO-F401RE (step 5 tested the validation mode only).
4. Train without the window mean (one change) and compare float, rounded int8 and truncated int8.
