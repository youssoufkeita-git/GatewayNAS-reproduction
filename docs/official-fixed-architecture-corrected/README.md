# Fixed-Architecture Checks Under the Final-Training Settings of the Paper's Text

Follow-up to [`../official-fixed-architecture/`](../official-fixed-architecture/). Same architectures, same data, same plain official code; only the final-training settings change. Nothing in the first folder is overwritten.

## Read this first

- **[`GatewayNAS_Fixed_Architecture_Corrected_Protocol_Check.md`](./GatewayNAS_Fixed_Architecture_Corrected_Protocol_Check.md)** - VWW, CIFAR-10 and Melanoma, five repeats each, compared repeat by repeat with the first round. A Word copy (`.docx`) is also included.

## The question

The sources do not agree on the final training of the image datasets:

| Setting | Paper's text | Official script `search_with_images.py` |
|---|---|---|
| Batch size | 128 | 16 |
| Validation split | 10% | 30% |

The first round followed the official script (**reading A**). This folder follows the paper's text (**reading B**). The question is how much of the gap to the paper's values depends on which reading is followed.

## Results

Each cell is the lowest to the highest of five independent trainings of the paper's own architecture. The note gives every repeat.

| Dataset | Architecture | Reading A (batch 16, 30%) | Reading B (batch 128, 10%) | Paper's value |
|---|---|---|---|---|
| VWW | (8, 3) | 74.23% to 75.60% | 74.66% to 76.62% | 78.3% |
| CIFAR-10 | (13, 4) | 69.37% to 71.32% | 71.03% to 72.02% | 70.9% |
| Melanoma | (9, 4) | 90.80% to 91.40% | 89.60% to 91.20% | 90.0% |

The three datasets do not respond to the change in the same way, and the note says so rather than reducing them to one statement.

## Reproducing this

Scripts are in [`scripts/`](./scripts/): `vww_paper_architecture_repeats_CORRECTED.py`, `cifar10_paper_architecture_repeats_CORRECTED.py` and `melanoma_paper_architecture_repeats_CORRECTED.py`. Each runs five repeats of the fixed architecture with `batch_size=128` and the `val_split` default of the official constructor (0.1). The plain official `GatewayNAS.py` must sit in the same folder, with a link to `stm32tflm`. Before running, verify:

```bash
grep -n "def load_images_train_and_val" GatewayNAS.py
```

It must show `(self, batch_size, cache)`, with no `split` parameter. Datasets, logs, per-repeat folders and trained models are not versioned.

## Status

Complete for VWW, CIFAR-10 and Melanoma. CWRU followed the paper's text from the start in the first round and is not rerun here.
