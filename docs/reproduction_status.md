# Reproduction Status

## 1. Objective

This repository records the reproduction of the GatewayNAS paper, with emphasis on reproducing the neural architecture search workflow and validating the resulting model on an embedded STM32 target.

## 2. VWW reproduction completed

The first completed experiment used the Visual Wake Words (VWW) task.

The workflow included:

1. inspection and adaptation of the official GatewayNAS implementation;
2. preparation of the VWW data pipeline;
3. GatewayNAS architecture search;
4. model training;
5. export to TensorFlow Lite;
6. preservation of the final artifacts;
7. conversion/deployment with STM32 X-CUBE-AI;
8. physical validation on a NUCLEO-F401RE board;
9. on-target profiling.

## 3. Preserved final artifacts

The local final-result directory was frozen before hardware validation. SHA-256 checks were performed on the following files:

- `resulting_architecture.json`
- `resulting_model.h5`
- `resulting_model.tflite`
- `search_with_images_stratified_reproduction.py`
- `GatewayNAS.py`

The recorded SHA-256 verification returned `OK` for all five files.

The exact hashes are retained in the local `FINAL_RUN_RESULT/SHA256SUMS.txt` archive and will be added to this repository together with the corresponding artifacts.

## 4. STM32 hardware validation

The resulting TensorFlow Lite model was analyzed with STM32 AI Tools 8.1.0 and deployed to a NUCLEO-F401RE board.

Reported model characteristics during target validation:

| Metric | Value |
|---|---:|
| Input | `(1, 50, 50, 3)` uint8 |
| Output | `(1, 1, 1, 2)` uint8 |
| Parameters | 3,803 |
| Weights | 3,944 B |
| Activations | 11,712 B |
| MACC | 1,448,482 |
| Target | STM32F401xD/E |
| Frequency | 84 MHz |
| Inference time | 74.478 ms/sample |
| Cycles/MACC | 4.32 |

The STM32 application build completed with **0 errors and 0 warnings**.

The STM32 AI validation used 10 random uint8 input samples generated with seed 42. Cross-validation between the reference model and the STM32 C model produced:

- accuracy: 100.00%
- RMSE: 0
- MAE: 0
- L2 relative error: 0
- NSE: 100%
- cosine similarity: 100%

These metrics establish numerical agreement between the reference and embedded implementations for the validation inputs. They must not be interpreted as the VWW test-set classification accuracy.

## 5. Model performance accuracy

The classification accuracy is tracked separately from the STM32 numerical cross-validation. The latest reported model-training result communicated during the reproduction work is **76.5% accuracy**. The exact training configuration and artifact corresponding to this value will be documented explicitly when the final experiment record is added.

## 6. Paper tables

### Table IV

The VWW reproduction provides a hardware/resource result for the NUCLEO-F401RE target. The target differs from the ultra-low-power MCUs used for the corresponding paper rows, so RAM/Flash comparisons are interpreted with the hardware difference explicitly stated.

### Table V

The paper reference rows for MCUNet, MicroNets, ColabNAS, and NanoNAS are treated as published reference values. They are comparison methods from the paper, not separate implementations that must automatically be configured on the NUCLEO-F401RE for this reproduction.

The GatewayNAS reproduction is reported as an additional experimental row.

## 7. Known scope limitations

Some paper experiments require hardware or measurement capabilities not present in the current setup, including Raspberry Pi based experiments and direct energy/power measurement. Such experiments are not represented as completed measurements unless the required setup is actually available and used.

## 8. Next reproduction stages

The paper describes experiments across four datasets/tasks:

- Visual Wake Words (VWW) — completed first phase;
- CIFAR-10 — to be evaluated;
- Melanoma Skin Cancer — to be evaluated;
- CWRU bearing time-series — to be evaluated, including the time-series experiment associated with Table VIII.

The CWRU experiment requires a separate time-series data pipeline and must not be treated as a simple replacement of the VWW image dataset.
