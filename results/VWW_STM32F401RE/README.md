# Visual Wake Words (VWW) Reproduction

## Experiment

This experiment reproduces the GatewayNAS image-classification workflow on the Visual Wake Words (VWW) dataset.

The dataset is not included in this repository. The experiment was conducted using the locally prepared VWW dataset.

## Search configuration

- Dataset: Visual Wake Words (VWW)
- Input shape: `(50, 50, 3)`
- Validation split: `0.3`
- Training cache: disabled
- Target MCU configuration used during NAS:
  - RAM upper bound: 40 KiB
  - Flash upper bound: 128 KiB
  - MACC upper bound: 2.74 MMACC
- Peak power constraint: 2.8 W
- Search time budget: 6 days
- Final training: 100 epochs
- Batch size: 16
- Learning rate: 0.01

## Resulting architecture

The GatewayNAS search produced the architecture:

- `k = 7`
- `c = 2`

The resulting architecture is stored in:

`models/resulting_architecture.json`

## Dataset-level classification result

The reproduced model achieved:

**Accuracy: 76.5%**

This value represents the classification performance obtained on the dataset evaluation and must be distinguished from the STM32 numerical validation result described below.

## Final model

The final trained model was converted to TensorFlow Lite and preserved as:

`models/resulting_model.tflite`

The corresponding Keras model is preserved as:

`models/resulting_model.h5`

## Model characteristics

According to the STM32 AI validation of the final TFLite model:

- Input: `(1, 50, 50, 3)` uint8
- Output: `(1, 2)` uint8
- Parameters: 3,803
- Weights: 3,944 bytes
- MACC: 1,448,482
- Activations/RAM: 11,712 bytes

## Hardware validation

The final TFLite model was deployed to a physical NUCLEO-F401RE board based on the STM32F401xD/E MCU.

The on-target profiling reported:

- Inference time: 74.478 ms/sample
- Cycles/MACC: 4.32
- Samples profiled: 10

The complete hardware validation is documented in:

`results/hardware_validation/STM32F401RE_validation.md`

## Important distinction: 76.5% vs 100%

Two different accuracy-related results must not be confused.

### 76.5% — dataset classification accuracy

This is the classification accuracy obtained for the VWW reproduction.

### 100% — STM32 AI cross-validation

STM32Cube.AI reported 100% cross accuracy when comparing the reference TFLite model with the generated STM32 C model using 10 randomly generated uint8 input samples.

This 100% value demonstrates numerical consistency between the reference and embedded implementations for those validation samples. It is not the VWW dataset classification accuracy.

## Reproducibility artifacts

The final code used for the reproduction is located in:

`code/GatewayNAS.py`

and

`code/search_with_images_stratified_reproduction.py`

The final architecture and model artifacts are preserved in the `models/` directory and their integrity is documented using SHA-256 hashes.
