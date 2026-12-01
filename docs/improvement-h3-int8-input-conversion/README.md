# H3, step 1: where does the int8 accuracy loss on CWRU come from?

Diagnosis only: no change to the method, no change to the official code.

## Question

On CWRU, the int8 model loses about 14 points of test accuracy compared with the float model when it is evaluated with the official test routine, while the same model reaches the float level when the input is rounded (H0 on CWRU, `../improvement-h0-search-criterion/`). Two things were changed at once in that comparison: rounding and clipping to [0, 255]. This study separates them and locates the loss.

The official test routine (`GatewayNAS.py`, test of the TFLite model) converts the float input with `image / input_scale + input_zero_point`, then `tf.dtypes.cast(image, tf.uint8)`. That cast truncates, and it does not clip: `tf.cast` of a value outside [0, 255] wraps around (TensorFlow 2.15.0 on the test machine: -1.3 gives 255, 256.3 gives 0, 300.7 gives 44).

## Protocol

- Cell (k, c) = (9, 5), CWRU, same data and Run 6 configuration as H0 (`h0_run_cwru.py`, `make_g`).
- 3 repetitions, one trained model each: float training 500 epochs, batch 128, lr 1e-2, best validation epoch, official full-integer conversion with 150 calibration samples. Seeds 100, 101, 102 (the seed is set before the data pipeline and the model).
- Same `.tflite` file and same 240 test windows for every variant.
- Four conversions of the input, 2 x 2: truncation or rounding, with or without clipping to [0, 255]. `trunc_noclip` is the official routine, `round_clip` is the "round" variant of H0.
- For each variant: accuracy of the TFLite model (uint8 input, int8 inside); accuracy of the float model fed with the dequantized input of that variant (isolates the input conversion from the int8 arithmetic); mean error and mean absolute error of the dequantized input in input levels (1 level = input scale = 0.0038).
- Controls: float model with the exact input, and with the input shifted by -0.5 and +0.5 level; fraction of input values outside [0, 255].
- Script written and committed before any measurement: `scripts/h3_int8_diagnosis.py`.

## Results (mean +- standard deviation over 3 models; `results/analysis.txt`)

| Variant | TFLite accuracy (uint8 input) | Float model on the dequantized input | Input bias (levels) | Mean absolute error (levels) |
|---|---|---|---|---|
| trunc_noclip (official) | 0.8181 +- 0.1100 | 0.8125 +- 0.0691 | -0.5001 | 0.5002 |
| trunc_clip | 0.8181 +- 0.1100 | 0.8125 +- 0.0691 | -0.5001 | 0.5002 |
| round_noclip | 0.9667 +- 0.0123 | 0.9639 +- 0.0020 | -0.0001 | 0.2505 |
| round_clip | 0.9667 +- 0.0123 | 0.9639 +- 0.0020 | -0.0001 | 0.2505 |

Float model: 0.9694 +- 0.0071 with the exact input; 0.8111 +- 0.0694 with the input shifted by -0.5 level; 0.9722 +- 0.0142 with the input shifted by +0.5 level.

Per model (float | trunc_noclip | trunc_clip | round_noclip | round_clip): rep 0: 0.9667 | 0.6958 | 0.6958 | 0.9542 | 0.9542; rep 1: 0.9625 | 0.7958 | 0.7958 | 0.9625 | 0.9625; rep 2: 0.9792 | 0.9625 | 0.9625 | 0.9833 | 0.9833.

Input range: scale 0.0038, zero point 0, representable range [0, 0.973]; x_train in [0, 1.000], x_test in [-0.0063, 1.0031]. Before the cast, 1 window out of 240 (0.42 %) has at least one value outside [0, 255].

## Reading

- The loss is caused by the truncation of the input. With truncation the accuracy is 0.818 on average (loss of 15.1 points against the float model), with rounding 0.967 (loss of 0.3 point, inside the variation between models).
- Clipping has no effect here: the clipped and unclipped variants are identical for every model. Only 1 window out of 240 is outside [0, 255].
- The loss does not come from the int8 arithmetic inside the network: the float model fed with the same truncated input falls to the same level (0.8125 against 0.8181), and the float model fed with the rounded input stays at 0.9639. A constant shift of the input by -0.5 level (0.0019 in input units, which is the average effect of truncation) reproduces the loss on the float model (0.8111).
- The size of the loss depends strongly on the trained model: 27.1, 16.7 and 1.7 points for the three models. With only three models the spread (std 0.11) is not well estimated.

## Not explained

- The float model is hurt by a shift of -0.5 level but not by +0.5 level (0.8111 against 0.9722). The cause is not tested.
- Why the sensitivity differs so much between trained models is not tested.

## Consequences (for the next steps, not tested here)

- The int8 "truncated" columns of H0 and H2 on CWRU contain this model-dependent artefact of the test routine; they should be read with it in mind. The int8 "rounded" columns are close to float accuracy.
- On a microcontroller, the conversion from the sensor value to the input integer should round, not truncate. This should be checked in the firmware on the board.
- Datasets whose inputs are integer-valued images were not checked.

## Limits

One cell, three models, one dataset, 240 test windows, one TensorFlow version (2.15.0). The clipping result rests on a single calibration of 150 samples per model, and a different calibration set could leave more windows outside [0, 255].

## Reproduce

From `scripts/` in the `gatewaynas` environment: `python h3_int8_diagnosis.py run --k 9 --c 5 --reps 3`, then `python h3_int8_diagnosis.py analyze`. The script imports `make_g` from `../../improvement-h0-search-criterion/scripts/h0_run_cwru.py`. Runtime: about 6 minutes per model on the test machine.

## Files

- `scripts/h3_int8_diagnosis.py`
- `results/h3_diag.jsonl`: one record per model (all measurements, per-class accuracy of each variant, TensorFlow version, cast probe)
- `results/analysis.txt`: output of the analysis command
