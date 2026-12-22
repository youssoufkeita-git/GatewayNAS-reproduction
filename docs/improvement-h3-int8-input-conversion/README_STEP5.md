# H3, step 5: does the board reproduce the PC result under each input conversion?

Status: design and predictions written BEFORE any board measurement. Results are added below in a separate section after the run.

## Question

Step 1 found that the int8 accuracy loss on CWRU came from the way the float test input is converted to uint8 in the test routine (truncation, with or without clipping), not from the int8 arithmetic inside the network. That result was obtained with the TensorFlow Lite interpreter on a PC.

Two questions for the NUCLEO-F401RE (STM32F401RE, Cortex-M4), using the ST tool X-CUBE-AI 8.1.0 (`stm32ai validate`, on-target mode):

1. With the same uint8 input bytes, does the board give the same accuracy as the PC interpreter, for each of the four conversion variants of step 1?
2. When the tool receives the float input itself, which of the four conversions does it apply?

This is a test of the board and of the ST tool. It says nothing about a firmware written by the user: no such firmware exists in this repository.

## Design

- Models: the step 1 recipe re-run unchanged (same code, seeds 100 + rep, cell k=9, c=5, repetitions 0 to 2, 500 epochs), with the .tflite files kept (`scripts/h3_board_keep_models.py`). The PC reference is computed on these retrained files, not on the step 1 numbers, because the retraining may not be bit-identical to step 1. The agreement with the step 1 recorded accuracy is reported, not assumed.
- Data: the same 240 CWRU test windows as step 1.
- PC reference: `scripts/h3_board_prepare.py` (same conversion code and same prediction function as step 1).
- Board arms, for each repetition:
  - Arm A: the float input (`x_test_float.npy`), converted by the tool.
  - Arm B: the uint8 bytes of each of the four variants (`rep<r>_<variant>_u8.npy`).
  - Fallback for arm B, only if the tool re-quantises uint8 arrays (accuracy near chance): the float grid arrays of the two clipped variants.
- Before any board run: `stm32ai analyze` on each model, to check that it fits the F401RE (512 KB flash, 96 KB RAM). If it does not fit, the step stops and this is reported.

## Predictions (fixed before the measurement)

- P1, kernel agreement. For every repetition and every variant, the board accuracy differs from the PC accuracy by at most 2 windows out of 240 (0.83 points), and the predicted class is the same on at least 238 of the 240 windows. The threshold of 2 windows is my choice; there is no prior measurement of the agreement between the board kernels and the TensorFlow Lite interpreter on these models.
- P2, tool conversion. No prediction on which variant the tool applies in arm A. The arm A accuracy is compared with the four PC accuracies of the same model and called a match only if it is within 2 windows of one variant and farther from the others. If it matches none, or two variants within 2 windows, it is reported as undetermined.
- If P1 fails on a variant, the difference is reported as is, with the per-window disagreement, and no explanation is claimed without a further test.

## Limits

- One cell (k=9, c=5), three repetitions, 240 test windows, one board, one tool version (X-CUBE-AI 8.1.0).
- `validate` sends the inputs from the PC and compares results; it is not a deployed application.
- No conclusion on image datasets or on any other firmware.

## Results

To be filled after the run.
