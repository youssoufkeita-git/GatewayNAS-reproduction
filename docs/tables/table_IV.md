# Table IV — VWW / Microcontroller Reproduction

## Purpose

This file records the current reproduction result corresponding to the VWW hardware/resource experiment and keeps the paper values conceptually separate from the locally measured result.

## Reproduction target

- Dataset/task: Visual Wake Words (VWW)
- Hardware: NUCLEO-F401RE
- MCU: STM32F401RE / STM32F401xD/E
- X-CUBE-AI: 8.1.0
- Target frequency during profiling: 84 MHz

## Our measured hardware result

| Metric | Our reproduction |
|---|---:|
| Architecture channels `k` | 7 |
| Architecture multiplier `c` | 2 |
| RAM reported by STM32 AI | 11,712 B (11.44 KiB) activations |
| Flash / model weights reported by STM32 AI | 3,944 B (3.85 KiB) weights |
| MACC | 1,448,482 |
| On-target latency | 74.478 ms/sample |

The values above are embedded-runtime measurements for the preserved TensorFlow Lite model and should be distinguished from the host-side model size and from the MCU's total available memory.

## Classification accuracy

The latest model-training accuracy reported during the reproduction work is 76.5%. The exact artifact/configuration associated with this accuracy will be linked here when the final training record is frozen.

## Interpretation

The NUCLEO-F401RE has more available memory than the ultra-low-power microcontrollers used in the paper's corresponding comparison rows. Therefore, RAM/Flash values must not be interpreted as a like-for-like hardware comparison. The purpose of this experiment is to validate that the searched model can be deployed and executed on a real STM32 target and to measure its embedded resource usage and latency.
