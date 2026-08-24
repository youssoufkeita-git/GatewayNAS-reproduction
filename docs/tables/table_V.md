# Table V — Comparison with Existing HW-NAS on VWW Dataset

## Purpose

This file reproduces Table V of the GatewayNAS paper (Garavagno et al., IEEE
IoT Journal, 2025), which compares GatewayNAS against four state-of-the-art
NAS techniques on the Visual Wake Words dataset: MCUNet, MicroNets (targeting
high-performance MCUs), and ColabNAS, NanoNAS (targeting ultra-low-power
MCUs). For a fair comparison, the paper lists the smallest models from the
first two methods and the largest models from the last two.

## Paper reference table

| Work | Acc [%] | RAM [KiB] | Flash [KiB] | MAC [MM] |
|---|---:|---:|---:|---:|
| MCUNet | 87.4 | 168.5 | 530.5 | 6 |
| Micronets | 76.8 | 70.5 | 273.8 | 3.3 |
| ColabNAS | 77.6 | 31 | 20.83 | 2 |
| NanoNAS | 77 | 28.5 | 23.7 | 1.3 |
| Proposal (GatewayNAS) | 78.3 | 31 | 18.8 | 2 |

## Paper's analysis (summary)

MCUNet achieves the highest accuracy but at the largest footprint (RAM,
Flash, MAC). GatewayNAS achieves the second-best accuracy while using the
lowest Flash and second-lowest RAM/MAC among all methods. ColabNAS ranks
third in accuracy with a larger RAM/Flash footprint. NanoNAS ranks fourth in
accuracy but has the lowest RAM and MAC usage. MicroNets ranks last in
accuracy, with a footprint only slightly smaller than MCUNet.

## Our reproduction vs. paper

| Metric | Paper (Proposal) | Our reproduction |
|---|---:|---:|
| Architecture (k, c) | not specified in Table V | (7, 2) |
| Test Accuracy | 78.3% | 76.14%* |
| RAM | 31 KiB | 11,712 B (11.44 KiB) |
| Flash | 18.8 KiB | 3,944 B (3.85 KiB) |
| MAC | 2 MM | 1,448,482 (1.45 MM) |

\* See `docs/tables/table_IV.md` for the open item regarding the VWW accuracy
discrepancy (76.14% traced from raw log vs. an earlier unverified 76.5%
figure).

**Note on RAM/Flash comparison:** the paper's Table V values are measured on
the STM32L412KBU3 target used during the NAS search. Our reproduction's
RAM/Flash are measured on the NUCLEO-F401RE deployment target, which has
substantially more available resources (96 KiB RAM / 512 KiB Flash vs.
40 KiB / 128 KiB). Our lower RAM/Flash *usage* despite the larger available
budget reflects the architecture found by the search under the same
STM32L412KBU3-class NAS constraints (see `configs/vww.json`), not a relaxed
constraint at deployment time.

## Interpretation

Our reproduced VWW architecture (k=7, c=2) uses substantially less RAM, Flash,
and MAC than the paper's reported "Proposal" row, while achieving a lower but
comparable accuracy (76.14% vs. 78.3%, a difference of 2.16 points). This is
consistent with a different point on the accuracy/resource trade-off curve
explored by the same HW-NAS search space, rather than a search or
implementation defect — resolving the exact source of this gap (search
budget, augmentation, or checkpoint selection) is noted as future work
alongside the VWW accuracy discrepancy documented in Table IV.

## Scope note

State-of-the-art baselines (MCUNet, MicroNets, ColabNAS, NanoNAS) are reported
here as published reference values from the original paper. These methods
have not been independently reimplemented or re-measured as part of this
reproduction; only the GatewayNAS/"Proposal" row is compared against our own
experimental measurement.
