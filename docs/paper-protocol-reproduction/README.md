# Training the Paper's Architectures Under the Paper's Own Protocol

New, self-contained set of scripts and results, separate from every earlier folder. The rule is "100% paper": where the paper states something explicitly, it is followed even if the official code differs; where the paper is silent and the official code supplies a detail that does not contradict the paper, the code's detail is kept. Nothing was added that neither source gives.

The search is not run. The paper's own architecture is trained directly, three times per dataset, and the accuracy is measured on the public test set with the int8 TFLite model (and, for comparison, the float model). Training ran on a CPU workstation (WSL2, TensorFlow 2.15).

## Results

Test accuracy (%) of three independent trainings. Every repeat is shown; the paper's single value is compared with the whole set, not with a mean. int8 is post-training quantization (PTQ), the final-training mode of the official script.

| Dataset | Architecture | Paper | int8, run 1 / 2 / 3 | float, run 1 / 2 / 3 |
|---|---|---|---|---|
| CIFAR-10 | (13,4) | 70.9 | 72.20 / 74.08 / 72.35 | 72.33 / 73.85 / 72.04 |
| Melanoma | (9,4) | 90.0 | 91.40 / 92.10 / 91.10 | 91.30 / 92.20 / 90.80 |
| CWRU | (6,4) | 99.5 | 84.17 / 89.17 / 80.42 | 99.58 / 99.58 / 98.75 |
| VWW | (8,3) | 78.3 | 75.68 / 75.85 / 75.49 | 76.93 / 75.65 / 76.70 |

Raw lines: [`results_summary.txt`](./results_summary.txt).

- CIFAR-10 and Melanoma: all three repeats are above the paper's value, in int8 and in float.
- VWW: no repeat reaches the paper's value (int8 75.49 to 75.85, float 75.65 to 76.93, paper 78.3). The cause is not identified.
- CWRU: in float, the paper's 99.5 sits inside the range of the repeats. The shortfall appears only after post-training int8 quantization.

### CWRU and int8

CWRU inputs are floating-point signals, unlike image pixels (integers), so quantizing the input matters. What was measured:

- The official test script converts the int8 test input with a plain cast (truncation). With quantization-aware training (QAT) this costs about 14 points (205 to 208 of 240 correct with truncation, 238 to 240 with rounding, three runs).
- Diagnostic on CWRU run 1 (no retraining), int8 test accuracy: PTQ with truncated input and 150 random calibration samples 84.58%; with rounded input 88.75% (150 samples) and 88.33% (all 950 samples); with float32 input 88.75%; float model 99.58%. Rounding recovers about 4 points; the rest of the PTQ loss remains. Calibration sample count is not the cause.
- QAT with rounded input: 99.17 to 100% (three runs). One QAT run each on CIFAR-10 (72.61%) and Melanoma (91.6%): rounding and truncation give the same result for images.

These QAT and diagnostic runs are single measurements per condition, not repeated at the scale of the table above.

## Protocol

From the paper (explicit): min-max preprocessing cell (Sec. III-B); base cell is one convolution layer; final training 100 epochs (500 for time series), validation split 10%, batch size 128, learning rate 1e-2, Adam, validation-based checkpointing, random horizontal flips and rotations in [-(2/5)pi, (2/5)pi]; 8-bit quantization, with both QAT and PTQ (Sec. V-E; the paper does not say which is used for which step).

From the official code (the paper is silent): input size 50x50 for VWW and 32x32 for CIFAR-10; seed 11 for the train/validation split; 150 calibration samples; Keras defaults; kernels (1,3) and pooling (1,2) for time series.

Assumptions of this work (neither source states them): min-max uses the fixed pixel range 0 to 255 for images and the training-set minimum and maximum for CWRU; Melanoma input is 50x50 (an assumption: the earlier fixed-architecture checks used 32x32, and the RAM of the deployed model has not been measured with 50x50 against the paper's 34 KiB); the original images are used without pre-resizing on disk.

Known differences between the official code and the paper that this folder resolves in favour of the paper: no min-max layer in the code, no augmentation in `train_resulting_architecture_process`.

Kept from the official code, because the paper is silent: the split between QAT and PTQ: the official code trains every candidate with QAT during the search (`evaluate_architecture_process`) and trains the final model in float, then applies PTQ (`train_resulting_architecture_process`, QAT line commented out); this folder therefore uses PTQ for the table above. The int8 test input is converted with a plain cast (`tf.cast(x / scale + zp, tf.uint8)`, which truncates), and the PTQ calibration uses 150 training samples. For the image datasets these are drawn from the shuffled training subset (seed 11); for CWRU `test_int8.py` takes the first 150 samples of `x_train.npy` in file order. All int8 numbers in the table above therefore use truncation. The CWRU diagnostic above (`requant_cwru.py`, `diag_cwru.py`) uses 150 randomly drawn samples instead, which is why its truncated figure (84.58%) differs from the table's run 1 (84.17%).

## Scripts

| File | Role |
|---|---|
| `scripts/train.py` | `python train.py image K C DIR SIZE` or `python train.py ts K C DIR_NPY`; saves `best_model.keras` and `epochs_log.csv` |
| `scripts/test_int8.py` | PTQ conversion (150 samples), prints `TEST int8` and `TEST float` |
| `scripts/run_all.sh` | three runs per dataset, order CIFAR-10, Melanoma, CWRU, VWW; writes `results/<dataset>/run<i>/` and `results/summary.txt`; CWRU path set with the `CWRU` environment variable |
| `scripts/requant_cwru.py`, `scripts/diag_cwru.py` | CWRU re-quantization and the four-variant diagnostic |
| `scripts/train_qat_ts.py`, `scripts/train_qat_img.py` | QAT training for CWRU and for the image datasets |

## Limits

Three repeats per setting show a spread but do not estimate a standard deviation. Seeds are not controlled apart from the split seed. One CPU workstation. The QAT and calibration checks are single runs. The VWW gap to the paper is not explained.
