# Reproduction Status

## 1. Objective

This repository records the reproduction study of the GatewayNAS paper, with emphasis on reproducing the neural architecture search workflow, generating optimized neural networks, converting them to embedded-friendly formats, and validating the resulting models on STM32 hardware.

The reproduction focuses on the complete pipeline:

1. dataset preparation;
2. GatewayNAS architecture search;
3. model training;
4. TensorFlow Lite conversion;
5. embedded deployment;
6. hardware validation and profiling.

---

## 2. VWW reproduction completed

The first completed experiment used the Visual Wake Words (VWW) image-classification task.

The workflow included:

1. inspection and adaptation of the official GatewayNAS implementation;
2. preparation of the VWW data pipeline;
3. GatewayNAS architecture search;
4. model training;
5. export to TensorFlow Lite;
6. preservation of the final artifacts;
7. conversion and deployment with STM32 X-CUBE-AI;
8. physical validation on a NUCLEO-F401RE board;
9. on-target inference profiling.

---

## 3. CIFAR-10 reproduction completed

The second completed experiment used the CIFAR-10 image-classification task.

The workflow included:

1. preparation of the CIFAR-10 dataset pipeline;
2. GatewayNAS architecture generation;
3. final model training;
4. TensorFlow Lite UINT8 quantized conversion;
5. CIFAR-10 test-set evaluation;
6. STM32F401RE deployment using STM32CubeMX and X-CUBE-AI;
7. on-target validation on a NUCLEO-F401RE board.

The final CIFAR-10 model characteristics are:

| Metric | Value |
|---|---:|
| Dataset | CIFAR-10 |
| Test samples | 10,000 |
| Input | `(1, 32, 32, 3)` uint8 |
| Output | `(1, 10)` uint8 |
| Model format | TensorFlow Lite UINT8 |
| Model size | 86 KB |
| Classification accuracy | 71.18% |

---

## 4. Preserved final artifacts

The final experiment artifacts are preserved separately for each reproduction stage.

For the CIFAR-10 STM32 deployment, the following files are stored:
results/CIFAR10_STM32F401RE/
├── accuracy.txt
├── hardware_results.txt
├── resulting_model.tflite
├── stm32ai_analyze.txt
└── stm32ai_validate.txt



The repository distinguishes between:

1. final reproducible artifacts used for reported results;
2. development attempts and intermediate versions retained locally as research history;
3. values reported from the original GatewayNAS paper.

---

## 5. STM32 hardware validation

The generated TensorFlow Lite models were analyzed and deployed using STM32 AI Tools 8.1.0 on a NUCLEO-F401RE board.

### VWW deployment results

| Metric | Value |
|---|---:|
| Input | `(1, 50, 50, 3)` uint8 |
| Output | `(1, 2)` uint8 |
| Parameters | 3,803 |
| Weights | 3,944 B |
| Activations | 11,712 B |
| MACC | 1,448,482 |
| Target | STM32F401xD/E |
| Frequency | 84 MHz |
| Inference time | 74.478 ms/sample |
| Cycles/MACC | 4.32 |

### CIFAR-10 deployment results

| Metric | Value |
|---|---:|
| Input | `(1, 32, 32, 3)` uint8 |
| Output | `(1, 10)` uint8 |
| MACC | 2,766,138 |
| Flash | 117.52 KB |
| RAM | 17.35 KB |
| Activations | 12.14 KB |
| Target | STM32F401xD/E |
| Frequency | 84 MHz |
| Inference time | 112.269 ms/sample |

The STM32 applications were successfully built and deployed on the NUCLEO-F401RE target.

---

## 6. STM32 AI numerical validation

The generated STM32 C models were validated against their TensorFlow Lite reference models using X-CUBE-AI.

The validation procedure used 10 generated random uint8 input samples with seed 42.

### VWW validation

Results:

- Cross accuracy: 100%
- RMSE: 0
- MAE: 0
- L2 relative error: 0
- NSE: 100%
- Cosine similarity: 100%

### CIFAR-10 validation

Results:

- Cross accuracy: 100%
- RMSE: 0
- MAE: 0
- Cosine similarity: 100%

These cross-validation metrics represent numerical agreement between the TensorFlow Lite reference model and the STM32 implementation. They must not be interpreted as classification accuracy on the dataset test set.

---

## 7. Model classification accuracy

The classification accuracy is tracked separately from STM32 numerical validation.

For VWW, the latest reported model-training result communicated during the reproduction work is **76.5% accuracy**.

For CIFAR-10, the final TensorFlow Lite UINT8 model was evaluated on the CIFAR-10 test set containing 10,000 samples and achieved **71.18% classification accuracy**.

---

## 8. Paper tables

### Table IV

The reproduced STM32F401RE experiments provide hardware/resource measurements for embedded deployment.

The target differs from some ultra-low-power microcontrollers used in the original paper; therefore, comparisons are interpreted with the hardware differences explicitly stated.

### Table V

The paper reference rows for MCUNet, MicroNets, ColabNAS, and NanoNAS are treated as published reference values.

These methods are not automatically reimplemented on the NUCLEO-F401RE unless the required experimental conditions are reproduced.

The GatewayNAS reproduction results are reported as independent experimental measurements.

---

## 9. Known scope limitations

Some experiments from the original paper require hardware or measurement capabilities that are not currently available, including Raspberry Pi-based experiments and direct energy/power measurements.

Such experiments are not reported as completed unless the required setup and measurement procedure are available.

---

## 10. Next reproduction stages

The paper describes experiments across four datasets/tasks:

- Visual Wake Words (VWW) — completed;
- CIFAR-10 — completed with TensorFlow Lite deployment and NUCLEO-F401RE hardware validation;
- Melanoma Skin Cancer — to be evaluated;
- CWRU bearing time-series — to be evaluated, including the time-series experiment associated with Table VIII.

The CWRU experiment requires a separate time-series data pipeline and must not be treated as a simple replacement of the image-classification datasets.
