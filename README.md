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

## Repository organization

```text
.
├── README.md
├── .gitignore
├── docs/
│   ├── reproduction_status.md
│   └── tables/
│       ├── table_IV.md
│       └── table_V.md
├── models/
├── experiments/
├── stm32/
├── results/
└── logs/
```

The repository will be extended as additional datasets and experiments are reproduced. In particular, the paper includes VWW, CIFAR-10, Melanoma Skin Cancer, and CWRU time-series data; the CWRU experiment is associated with the time-series evaluation in Table VIII.

## Reproducibility policy

The repository distinguishes between:

1. **final reproducible artifacts** used for the reported result;
2. **development attempts and intermediate versions**, which are retained locally as research history but are not automatically included in the main repository;
3. **paper reference values**, which are identified as values taken from the original paper rather than measurements performed in this reproduction.

Large datasets, temporary files, caches, and generated build directories are excluded unless they are specifically required and legally/technically appropriate to share.
