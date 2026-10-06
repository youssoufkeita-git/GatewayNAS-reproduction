# GatewayNAS - Fixed-Architecture Reproduction Check: CWRU with the Dataset Built by BearingNAS's Released Script

*Does the way the CWRU dataset is built change where the paper's own value falls relative to the repeats?*

Youssouf Keita - M.Tech Thesis, VLSI Design and Embedded Systems, KIIT University

## 1. Purpose and Scope

The earlier CWRU fixed-architecture check (see `docs/official-fixed-architecture/`) trained the paper's own CWRU architecture, (k=6, c=4), five times with the plain official code. None of the five repeats reached the paper's claimed 99.5%, and the repeats were widely spread (86.25% to 97.92%). That check used a dataset built by this reproduction from the description in the BearingNAS paper (arXiv:2607.18287), because the GatewayNAS paper gives no CWRU preprocessing details.

BearingNAS comes from the same author group and also publishes a script that builds its CWRU dataset (`build_numpy_dataset.py`, public repository). Reading that script showed that it does not do everything the paper text describes. This note documents two controlled changes of the dataset, with the architecture, the code and the training protocol held fixed:

1. the dataset built by the released script, run unmodified;
2. a chronological variant of that dataset, which differs from the first by a single change: the random shuffle of the segments is removed.

This is a separate line of work from the thesis's main investigation and from the earlier fixed-architecture checks. It uses none of the corrections made elsewhere in this project.

## 2. Methodology

Identical to the earlier CWRU check in every respect except the dataset:

- The GatewayNAS.py used is the plain, unmodified official file, confirmed at the start of every run to have no `split` parameter (the script aborts otherwise).
- Algorithm 1-3 search never runs. The architecture is written directly into `resulting_architecture.json` as `{"k": 6, "c": 4}` before each repeat, then the official, unmodified `train_resulting_architecture` and `test_tflite_model` methods are called as published.
- Final training: batch size 128, validation split left at the constructor default (0.1), 500 epochs, learning rate 0.01, raw (not normalized) data.
- Five repeats per dataset, run sequentially, same machine, CPU only.

The only data-format step added is a cast from float64 to float32 in memory, because the BearingNAS script saves float64 arrays and the earlier dataset was float32. The files on disk are not modified.

## 3. The Datasets

The ten recordings are the same in all datasets (CWRU files 97, 105, 118, 130, 144, 156, 169, 185, 209 and 222, downloaded from the CWRU Bearing Data Center on 5 October 2026). `build_numpy_dataset.py` was cloned from the public BearingNAS repository on the same day. The segment length is 512 samples in every dataset.

| Property | BearingNAS paper text | Released script (random split) | Chronological variant | Earlier dataset of this reproduction |
|---|---|---|---|---|
| Sensor channel | drive-end | fan-end (variable `X..._FE_time`) | fan-end | drive-end |
| Normal recording (97.mat, native 48 kHz) | recordings described as downsampled to 12 kHz | no resampling step | no resampling step | downsampled to 12 kHz |
| Segments per class | 200 | 200 | 200 | 119 (limited by the Normal recording at 12 kHz) |
| Total segments | 2,000 | 2,000 | 2,000 | 1,190 |
| Split | strict chronological 70/10/20 | segments shuffled at random per class, then 160 train and 40 test per class | first 160 segments in time order for training, last 40 for testing | 95 train and 24 test per class |
| Resulting arrays | not applicable | 1,600 train, 400 test | 1,600 train, 400 test | 950 train, 240 test |
| Validation set | not applicable | carved from the training set by GatewayNAS.py (10%, 160 segments) | same | carved from the training set (10%, 95 segments) |

The chronological variant (`build_numpy_dataset_chronological.py`) is the released script with exactly two lines removed, the ones that shuffle the segments (`ids = np.random.permutation(...)` and `data = data[ids]`). Its output was checked on synthetic recordings whose sample values encode their position: the training set is segments 0 to 159 in order and the test set is segments 160 to 199 in order, for every class including Normal. Without the shuffle the script is deterministic: two executions give identical files. Fingerprint (md5 of `x_train.npy`) of the chronological dataset: `4cbf2a1c3a9b909d2161c5d944ce8cc7`.

The shuffle in the released script is not seeded, so the random-split dataset is one random draw. It was built once and the same files were used for all five repeats. Its fingerprint (md5 of `x_train.npy`) is `d47058ad773a89136f06b8b32a0dcbfb`; it was computed after the runs, from the files in the dataset folder, and the dataset was built only once.

## 4. Results

Test set: 400 segments, so one misclassified segment moves the accuracy by 0.25 percentage points. RAM and Flash were identical in every repeat of both experiments (RAM 9,216 B, Flash 13,208 B, measured with `stm32tflm`), as expected since the architecture does not change, and identical to the earlier CWRU check.

### 4.1 Released script, random split

| Repeat | Test accuracy | Gap to paper's 99.5% | Training wall-clock |
|---|---|---|---|
| 1 | 98.75% | -0.75 pp | 224s |
| 2 | 99.75% | +0.25 pp | 154s |
| 3 | 99.50% | 0.00 pp | 145s |
| 4 | 99.25% | -0.25 pp | 144s |
| 5 | 99.25% | -0.25 pp | 145s |

Range: 98.75% to 99.75%, a spread of 1.00 percentage point. The paper's claimed value falls inside this range. The first repeat was slower than the others, likely because of start-up overhead; this was not investigated.

### 4.2 Chronological variant

| Repeat | Test accuracy | Gap to paper's 99.5% | Training wall-clock |
|---|---|---|---|
| 1 | 99.25% | -0.25 pp | 228s |
| 2 | 97.75% | -1.75 pp | 224s |
| 3 | 98.75% | -0.75 pp | 226s |
| 4 | 99.00% | -0.50 pp | 222s |
| 5 | 99.25% | -0.25 pp | 224s |

Range: 97.75% to 99.25%, a spread of 1.50 percentage points. None of the five repeats reaches the paper's 99.5%; the closest two are one test segment below it. The repeats were slower than those of 4.1 (about 225s against about 145s); the cause was not investigated.

## 5. Comparison Across the Datasets

Each column is a set of independent trainings of the same architecture with the same code and protocol; repeats with the same number are not paired.

| | Earlier dataset (built from the paper text) | Released script, random split | Released script, chronological split |
|---|---|---|---|
| Repeats, in order | 95.42, 92.92, 86.25, 97.50, 97.92 | 98.75, 99.75, 99.50, 99.25, 99.25 | 99.25, 97.75, 98.75, 99.00, 99.25 |
| Range | 86.25% to 97.92% | 98.75% to 99.75% | 97.75% to 99.25% |
| Spread | 11.67 pp | 1.00 pp | 1.50 pp |
| Paper's 99.5% inside the range? | No, 0 of 5 repeats reach it | Yes: one repeat equal, one above, three below | No, 0 of 5 reach it; closest two are 0.25 pp below |
| Test set size | 240 segments (0.42 pp per segment) | 400 segments (0.25 pp per segment) | 400 segments (0.25 pp per segment) |

## 6. Observations

These are observations on the numbers above, not a settled conclusion.

With the architecture, the code and the training protocol held fixed, changing how the dataset is built moves CWRU from a result that never comes close to the paper's value (86.25% to 97.92%) to results at 97.75% to 99.75%, the paper's 99.5% being inside the range with the random split and just above it with the chronological split. For the reproduction of CWRU, the construction of the dataset has more influence on the outcome than the training.

The chronological variant tests one of the two properties flagged as suspicious in the released script. Removing the random shuffle lowers the range by roughly half a point at the top (99.75% to 99.25%) and by one point at the bottom (98.75% to 97.75%), but the two ranges overlap between 98.75% and 99.25%, and with five repeats per dataset the difference cannot be distinguished from repeat-to-repeat variation. The random shuffle therefore does not explain the large difference with the earlier dataset; at most it accounts for a small part of the score.

The remaining differences between the earlier dataset and the released-script datasets were not isolated: the sensor channel (drive-end against fan-end), the handling of the Normal recording (resampled to 12 kHz against left at 48 kHz), the number of segments (950 training segments against 1,600) and the size of the test and validation sets (240 and 95 segments against 400 and 160). Two of these also act on measurement noise independently of what the model learns, which can reduce the spread between repeats. In the released-script datasets the Normal recording is sampled at four times the rate of the fault recordings, and a model could use this difference; this was not tested.

In the chronological variant the test segments are the last 40 of the 200 segments taken from each recording, directly after the training segments, with no gap. Dependence between neighbouring segments at the boundary is reduced but not excluded.

The comparison also shows a pattern that already appeared with GatewayNAS: the published description and the released code do not describe the same protocol. For GatewayNAS the differences concern the final-training batch size and validation split; for BearingNAS they concern the sensor channel, the resampling and the split.

## 7. Caveats

- The random-split dataset is one random draw; variability between different draws was not measured. The chronological dataset is deterministic.
- Five repeats per dataset is a modest sample, and the overlap between the ranges of 4.1 and 4.2 limits what can be concluded from their difference.
- This experiment does not show that GatewayNAS's own CWRU result was obtained with this dataset construction. The GatewayNAS paper gives no CWRU preprocessing, and the link rests on circumstantial agreement with BearingNAS (same author group, the same 99.50% accuracy, and a RAM figure derived from BearingNAS's own comparison).
- All training was done on one machine, CPU only. Random seeds are not controlled.
- The comparison with the earlier dataset mixes several differences, as explained in Section 6.

## 8. Status

Two experiments complete, five repeats each: the released script's dataset with the random split, and its chronological variant. Variants that would isolate the other factors (drive-end channel, resampled Normal recording) have not been run.
