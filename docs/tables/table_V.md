# Table V — Comparison with Other HW-NAS Methods

## Interpretation

Table V is a comparison table from the paper. MCUNet, MicroNets, ColabNAS, and NanoNAS are published comparison methods; they are not four additional methods that must be installed on the NUCLEO-F401RE simply to reproduce the GatewayNAS row.

The paper values are treated as reference values. The locally reproduced GatewayNAS result is reported separately.

## Paper reference values

| Method | Accuracy | RAM | Flash | MACC |
|---|---:|---:|---:|---:|
| MCUNet | 87.4% | 168.5 KiB | 530.5 KiB | 6 MM |
| MicroNets | 76.8% | 70.5 KiB | 273.8 KiB | 3.3 MM |
| ColabNAS | 77.6% | 31.5 KiB | 20.83 KiB | 2 MM |
| NanoNAS | 77.0% | 28.5 KiB | 23.7 KiB | 1.3 MM |
| GatewayNAS proposal (paper) | 78.3% | 31 KiB | 18.8 KiB | 2 MM |

## Our GatewayNAS reproduction

| Metric | Our result |
|---|---:|
| Accuracy | 76.5% (latest reported training result) |
| RAM | 11,712 B activations in STM32 AI target report |
| Weights | 3,944 B |
| MACC | 1,448,482 |
| Target | NUCLEO-F401RE / STM32F401RE |

## Comparison note

The paper's comparison rows should be cited as published reference values. The locally measured GatewayNAS values come from the reproduction and hardware validation. Because the hardware target and measurement conventions are not necessarily identical, the numbers should be compared with the methodological context included in the final report rather than treated as perfectly controlled head-to-head measurements.
