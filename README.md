# GatewayNAS Reproduction

Reproduction study of **GatewayNAS: Searching Neural Architectures for Sensor Nodes on IoT Gateways**, including neural architecture search, model training, STM32 deployment, and hardware validation.

## Current status

The first reproduction phase has been completed on the **Visual Wake Words (VWW)** image-classification task.

### Completed

- GatewayNAS search and model generation for VWW
- Model training and TensorFlow Lite conversion
- Final model preservation and SHA-256 integrity verification
- STM32F401RE deployment using STM32CubeMX / X-CUBE-AI
- Physical validation on a NUCLEO-F401RE board
- On-target inference profiling
- Reproduction work associated with Tables IV and V

### Current hardware target

- Board: NUCLEO-F401RE
- MCU: STM32F401RE / STM32F401xD/E
- CPU: ARM Cortex-M4
- Clock used for profiling: 84 MHz
- Internal Flash: 512 KB
- Internal RAM: 96 KB
- X-CUBE-AI: 8.1.0

## Final VWW model currently preserved

- Input: `(1, 50, 50, 3)` uint8
- Output: `(1, 2)` uint8
- Parameters: 3,803
- Weights: 3,944 bytes
- Activations/RAM reported by STM32 AI: 11,712 bytes
- MACC: 1,448,482
- On-target inference time: 74.478 ms per sample
- Cycles/MACC: 4.32

The STM32 AI validation used 10 generated random input samples. The reported 100% cross accuracy refers to numerical agreement between the reference TFLite model and the generated STM32 C model for those validation samples; it is **not** the classification accuracy of the model on the VWW test set.


## Environment setup

```bash
conda env create -f environment.yml
conda activate gatewaynas
pip install -r requirements.txt
```

The environment uses Python 3.11 with TensorFlow 2.15 / tf-keras 2.15.
`environment.yml` defines the base conda environment; `requirements.txt`
pins the exact pip-installed package versions (TensorFlow, scikit-learn,
pycocotools, etc.) used for this reproduction.


## CIFAR-10 reproduction and STM32F401RE deployment

The second reproduction phase was completed on the **CIFAR-10 image-classification task** using the GatewayNAS pipeline.

### Completed

- GatewayNAS search and architecture generation for CIFAR-10
- Final model training and preservation
- TensorFlow Lite UINT8 quantized conversion
- CIFAR-10 test evaluation
- STM32F401RE deployment using STM32CubeMX / X-CUBE-AI
- On-target inference validation on NUCLEO-F401RE

### Final CIFAR-10 model

- Dataset: CIFAR-10
- Test samples: 10,000
- Input: `(1, 32, 32, 3)` uint8
- Output: `(1, 10)` uint8
- Model format: TensorFlow Lite UINT8
- Model size: 86 KB
- Test accuracy: 71.18%

### STM32F401RE hardware results

| Metric | Value |
|---|---:|
| Board | NUCLEO-F401RE |
| MCU | STM32F401xD/E |
| Core | ARM Cortex-M4 |
| Clock frequency | 84 MHz |
| MACC | 2,766,138 |
| Flash | 117.52 KB |
| RAM | 17.35 KB |
| Activations | 12.14 KB |
| On-target inference latency | 112.269 ms |

### STM32 validation

The generated STM32 C model was validated against the TensorFlow Lite reference model using X-CUBE-AI.

Validation results:

- Samples: 10 random inputs
- Cross accuracy: 100%
- RMSE: 0
- MAE: 0
- Cosine similarity: 100%

The cross accuracy represents numerical agreement between the reference model and the STM32 implementation. It does not represent the CIFAR-10 classification accuracy.

Detailed results are available in:
results/CIFAR10_STM32F401RE/
├── accuracy.txt
├── hardware_results.txt
├── resulting_model.tflite
├── stm32ai_analyze.txt
└── stm32ai_validate.txt



The repository will be extended as additional datasets and experiments are reproduced. In particular, the paper includes VWW, CIFAR-10, Melanoma Skin Cancer, and CWRU time-series data; the CWRU experiment is associated with the time-series evaluation in Table VIII.

## Reproducibility policy

The repository distinguishes between:

1. **final reproducible artifacts** used for the reported result;
2. **development attempts and intermediate versions**, which are retained locally as research history but are not automatically included in the main repository;
3. **paper reference values**, which are identified as values taken from the original paper rather than measurements performed in this reproduction.

Large datasets, temporary files, caches, and generated build directories are excluded unless they are specifically required and legally/technically appropriate to share.
