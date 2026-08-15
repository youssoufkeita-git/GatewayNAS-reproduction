# STM32F401RE Hardware Validation

## Target

- Board: NUCLEO-F401RE
- MCU: STM32F401xD/E
- CPU: ARM Cortex-M4
- Clock: 84 MHz
- X-CUBE-AI: 8.1.0
- STM32CubeProgrammer: 2.22.0

## Model

- Model: `resulting_model.tflite`
- Input: `(1, 50, 50, 3)` uint8
- Output: `(1, 2)` uint8
- Parameters: 3,803
- Weights: 3,944 bytes
- Activations: 11,712 bytes
- MACC: 1,448,482

## On-target profiling

The model was executed on the physical NUCLEO-F401RE board.

- Samples: 10
- Inference time: 74.478 ms/sample
- Cycles/MACC: 4.32
- Total counter: 6,256,115 cycles

## STM32 AI validation

STM32Cube.AI generated and executed the C model on the target board using 10 randomly generated uint8 input samples.

Cross-validation results:

- Accuracy: 100.00%
- RMSE: 0.000000000
- MAE: 0.000000000
- L2 relative error: 0.000000000
- NSE: 100.00%
- Cosine similarity: 100.00%

## Important interpretation

The 100% cross-accuracy reported by STM32Cube.AI is a numerical consistency result between the reference TFLite model and the generated STM32 C model for the 10 validation samples.

It must not be interpreted as the classification accuracy of the GatewayNAS model on the Visual Wake Words dataset.

The dataset-level classification accuracy obtained during the reproduction is reported separately in the experiment results.
