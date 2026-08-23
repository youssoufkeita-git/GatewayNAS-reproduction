# Table IV — GatewayNAS Reproduction (VWW / CIFAR-10 / Melanoma)

## Purpose

This file records the reproduction results corresponding to Table IV of the
GatewayNAS paper (Garavagno et al., IEEE IoT Journal, 2025), covering the
Visual Wake Words (VWW), CIFAR-10, and Melanoma Skin Cancer experiments.
Paper reference values are kept explicitly separate from locally measured
results.

## Reproduction target

- Hardware: NUCLEO-F401RE
- MCU: STM32F401RE / STM32F401xD/E, ARM Cortex-M4 @ 84 MHz
- RAM: 96 KB, Flash: 512 KB, CoreMark: 285
- X-CUBE-AI: 8.1.0
- STM32CubeIDE: 2.1.0 / STM32CubeMX: 6.17.0

Note: the original paper evaluates each dataset on the smallest ultra-low-power
MCU able to satisfy the target constraints (L010RBT6, U083RCT6, or L412KBU3
depending on the dataset). The F401RE used in this reproduction has
substantially more RAM/Flash than all three, so RAM/Flash totals are not a
like-for-like comparison — only the highest-resource paper row (typically
L412KBU3) is used as the closest reference point.

---

## VWW — Visual Wake Words

### Paper reference (closest row: L412KBU3, k=8, c=3)

| Metric | Paper value |
|---|---:|
| Architecture (k, c) | (8, 3) |
| Test Accuracy | 78.3% |
| Latency | 79.1 ms |
| RAM | 31 KiB |
| Flash | 18.8 KiB |
| MACC | 2 MM |

### Our reproduction

| Metric | Value |
|---|---:|
| Architecture (k, c) | (7, 2) |
| Test Accuracy (TFLite) | 76.14% (raw log value: 0.761384787194441) |
| On-target latency | 74.478 ms |
| Weights (Flash) | 3,944 B (3.85 KiB) |
| Activations (RAM) | 11,712 B (11.44 KiB) |
| MACC | 1,448,482 (1.45 MM) |
| Cross-accuracy (TFLite vs. STM32 C model) | 100% |

Open point: an earlier communicated figure of 76.5% is not traceable to a
raw log value and is superseded by 76.14%, which was independently confirmed
from the training log. The discrepancy has not yet been formally documented
or explained (e.g., checkpoint selection, rounding, or reporting error) and
remains an open item.

---

## CIFAR-10

### Paper reference (closest row: L412KBU3, k=13, c=4)

| Metric | Paper value |
|---|---:|
| Architecture (k, c) | (13, 4) |
| Test Accuracy | 70.9% |
| Latency | 97.5 ms |
| RAM | 21.5 KiB |
| Flash | 65.2 KiB |
| MACC | 2.1 MM |

### Our reproduction

| Metric | Value |
|---|---:|
| Architecture (k, c) | (15, 4) |
| Test Accuracy | 71.18% (+0.28 pt vs. paper) |
| On-target latency | 112.269 ms |
| Flash (total, incl. runtime) | 117,524 B (114.77 KiB) |
| RAM (total, incl. runtime) | 17,348 B (16.94 KiB) |
| MACC | 2,766,138 (2.77 MM) |
| Cross-accuracy (TFLite vs. STM32 C model) | 100% |

Note on Flash comparison: the paper's Flash figure (65.2 KiB) is measured
via stm32tflm (weights only, no runtime). Our reported Flash total (114.77
KiB) includes approximately 41.93 KiB of TFLite Micro runtime library in
addition to the 72.84 KiB of pure weights — the pure-weights figure is close
to the stm32tflm measurement taken during the NAS search stage (86,272 B),
which is consistent with expectations.

---

## Melanoma Skin Cancer

### Paper reference (closest row: L412KBU3, k=9, c=4)

| Metric | Paper value |
|---|---:|
| Architecture (k, c) | (9, 4) |
| Test Accuracy | 90% |
| Latency | 129.8 ms |
| RAM | 34 KiB |
| Flash | 35.7 KiB |
| MACC | 2.6 MM |

### Our reproduction

| Metric | Value |
|---|---:|
| Architecture (k, c) | (12, 5) |
| Test Accuracy | 92.10% (+2.10 pt vs. paper) |
| On-target latency | 72.535 ms |
| Weights (Flash) | 72,188 B (70.50 KiB) |
| Activations (RAM) | 10,736 B (10.48 KiB) |
| MACC | 1,862,365 (1.86 MM) |
| Firmware Flash (total, incl. runtime) | approx. 236 KB |
| Firmware RAM (total, incl. runtime) | approx. 28 KB |
| Cross-validation (accuracy match / RMSE / MAE / cosine sim.) | 100% / 0 / 0 / 100% |

Note: despite a larger architecture (k=12, c=5 vs. paper's k=9, c=4), our
model uses fewer MACs (1.86 MM vs. 2.6 MM) while achieving higher accuracy
and roughly half the latency — consistent with the F401RE's higher clock and
larger available resources compared to the L412KBU3 used in the paper.

---

## Summary — reproduction vs. paper (closest comparable row)

| Dataset | Paper Acc. | Our Acc. | Delta | Paper Lat. | Our Lat. | Cross-val. |
|---|---:|---:|---:|---:|---:|---:|
| VWW | 78.3% (see note) | 76.14% | -2.16 | 79.1 ms | 74.478 ms | 100% |
| CIFAR-10 | 70.9% | 71.18% | +0.28 | 97.5 ms | 112.269 ms | 100% |
| Melanoma | 90% | 92.10% | +2.10 | 129.8 ms | 72.535 ms | 100% |

Note: the VWW accuracy comparison uses the paper's L412KBU3 row (k=8,c=3,
78.3%) as the closest reference; the 76.14%/76.5% internal discrepancy above
should be resolved before treating this delta as final.

## Interpretation

Across all three datasets, cross-validation between the TFLite reference
model and the deployed STM32 C model is perfect (100% match, 0 RMSE/MAE),
confirming deployment correctness. Classification accuracy is at or above the
paper's closest comparable configuration for CIFAR-10 and Melanoma. The VWW
result requires the accuracy discrepancy above to be resolved before drawing
a final conclusion.

## NAS search constraints

All three datasets were searched under the same STM32L412KBU3-class
constraints (RAM 40,960 B, Flash 131,072 B, MACC 2,740,000, peak power 2.8 W).
These bounds are fixed by the target MCU class, not by the dataset — see
configs/vww.json, configs/cifar10.json, and configs/melanoma.json for the
full parameters and source script references.
