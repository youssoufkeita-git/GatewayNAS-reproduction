# GatewayNAS Reproduction

Reproduction study of **GatewayNAS: Searching Neural Architectures for Sensor
Nodes on IoT Gateways** (Garavagno et al., IEEE Internet of Things Journal,
2025), covering neural architecture search, model training, TensorFlow Lite
conversion, STM32 embedded deployment, and on-target hardware validation.

## Status overview

| Dataset | NAS search | Training | TFLite conversion | STM32 deployment | On-target validation | Status |
|---|:---:|:---:|:---:|:---:|:---:|---|
| Visual Wake Words (VWW) | Done | Done | Done | Done | Done | Completed |
| CIFAR-10 | Done | Done | Done | Done | Done | Completed |
| Melanoma Skin Cancer | Done | Done | Done | Done | Done | Completed |
| CWRU (time series, Table VIII) | Not started | Not started | Not started | Not started | Not started | Not started |

Detailed results, per-dataset metrics, and paper-vs-reproduction comparisons
are tracked in [`docs/reproduction_status.md`](docs/reproduction_status.md)
and [`docs/tables/`](docs/tables/).

## Hardware target

- Board: NUCLEO-F401RE
- MCU: STM32F401RE / STM32F401xD/E, ARM Cortex-M4 @ 84 MHz
- Internal Flash: 512 KB — Internal RAM: 96 KB — CoreMark: 285
- X-CUBE-AI: 8.1.0 — STM32CubeIDE: 2.1.0 — STM32CubeMX: 6.17.0

## Repository organization

```text
.
├── README.md
├── LICENSE
├── environment.yml           # conda environment (Python 3.11)
├── requirements.txt          # pinned pip dependencies (TensorFlow 2.15, tf-keras 2.15, ...)
├── configs/                  # NAS search constraints per dataset (RAM/Flash/MACC/power)
│   ├── vww.json
│   ├── cifar10.json
│   └── melanoma.json
├── .gitignore
├── src/
│   ├── nas_search.py               # GatewayNAS architecture search
│   └── search_stratified.py        # stratified-split search/training pipeline
├── docs/
│   ├── reproduction_status.md      # overall progress tracker
│   └── tables/
│       ├── table_IV.md             # VWW / CIFAR-10 / Melanoma vs. paper
│       └── table_V.md              # state-of-the-art comparison
├── models/
│   └── VWW/
│       ├── resulting_model.h5
│       ├── resulting_model.tflite
│       ├── resulting_architecture.json
│       └── SHA256SUMS.txt
└── results/
    ├── VWW_STM32F401RE/
    │   ├── README.md
    │   └── hardware_results.md
    ├── CIFAR10_STM32F401RE/
    │   ├── accuracy.txt
    │   ├── hardware_results.txt
    │   ├── resulting_model.tflite
    │   ├── stm32ai_analyze.txt
    │   └── stm32ai_validate.txt
    └── Melanoma_STM32F401RE/
        ├── accuracy.txt
        ├── hardware_results.txt
        ├── resulting_model_melanoma.tflite
        ├── stm32ai_analyze.txt
        └── stm32ai_validate.txt
```

## Environment setup

```bash
conda env create -f environment.yml
conda activate gatewaynas
pip install -r requirements.txt
```

The environment uses Python 3.11 with TensorFlow 2.15 / tf-keras 2.15.
`environment.yml` defines the base conda environment; `requirements.txt`
pins the exact pip-installed package versions (TensorFlow, scikit-learn,
pycocotools, etc.) used throughout this reproduction.

## Results summary

Full comparison tables against the original paper are in
[`docs/tables/table_IV.md`](docs/tables/table_IV.md). Short summary:

| Dataset | Architecture (k, c) | Test Accuracy | On-target latency | Cross-validation |
|---|:---:|---:|---:|---:|
| VWW | (7, 2) | 76.14%* | 74.478 ms | 100% |
| CIFAR-10 | (15, 4) | 71.18% | 112.269 ms | 100% |
| Melanoma | (12, 5) | 92.10% | 72.535 ms | 100% |

\* An earlier communicated figure of 76.5% is not traceable to a raw training
log and is superseded by 76.14%, confirmed from the raw log value. This
discrepancy is documented as an open item in
[`docs/tables/table_IV.md`](docs/tables/table_IV.md).

Cross-validation refers to numerical agreement between the TensorFlow Lite
reference model and the deployed STM32 C model on 10 generated input
samples — it is **not** the dataset classification accuracy.

## Reproducibility policy

The repository distinguishes between:

1. **Final reproducible artifacts** used for the reported results.
2. **Development attempts and intermediate versions**, retained locally as
   research history but not automatically included in the main repository.
3. **Paper reference values**, always explicitly identified as values taken
   from the original GatewayNAS paper rather than measurements performed in
   this reproduction.

Large datasets, temporary files, caches, and generated build directories are
excluded from version control unless specifically required and
technically/legally appropriate to share.

## Known scope limitations

Some experiments from the original paper require hardware or measurement
capabilities not currently available, including Raspberry Pi-based
experiments (Table VII) and direct energy/power measurements. These are not
reported as completed until the required setup is available.

## Next steps

- Build the CWRU time-series data pipeline for the Table VIII reproduction.
- Complete Table V baseline comparisons.
- Confirm hardware availability (Raspberry Pi + power meter) to unlock
  Table VII.
- Formally resolve and document the VWW 76.14% vs. 76.5% accuracy
  discrepancy.

## References

- Garavagno et al., "GatewayNAS: Searching Neural Architectures for Sensor
  Nodes on IoT Gateways," IEEE Internet of Things Journal, vol. 12, no. 21,
  1 November 2025.
- NanoNAS (same research group as GatewayNAS) — companion paper on
  lightweight neural architecture search for constrained devices.
- Tran, Lin, Hu, "ELASTIC," IEEE Transactions on Computers, 2026 —
  companion paper on adaptive model compression for edge deployment.
