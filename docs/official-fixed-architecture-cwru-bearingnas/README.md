# CWRU Fixed-Architecture Checks on Datasets Built by BearingNAS's Released Script

Follow-up to the CWRU check of [`../official-fixed-architecture/`](../official-fixed-architecture/). Same architecture (6, 4), same plain official code, same training (batch size 128, validation split 0.1, 500 epochs); only the dataset changes.

## Read this first

- **[`GatewayNAS_Fixed_Architecture_CWRU_BearingNAS_Dataset_Check.md`](./GatewayNAS_Fixed_Architecture_CWRU_BearingNAS_Dataset_Check.md)** - protocol, datasets, every repeat, comparison and caveats.

## The question

The GatewayNAS paper does not describe how its CWRU data was built. The BearingNAS paper (same author group, arXiv:2607.18287) describes a protocol and releases a script that builds its dataset, and the script does not do everything the text says (it reads the fan-end channel instead of the drive-end one, does not resample the Normal recording, and shuffles the segments at random instead of splitting them chronologically). Does the way the dataset is built change where the paper's 99.5% falls relative to the repeats?

## Results

Each row is five independent trainings. The note gives every repeat.

| Dataset | Test set | Range | Paper's 99.5% inside? |
|---|---|---|---|
| Built from the paper text (this project's `src/prepare_cwru.py`) | 240 segments | 86.25% to 97.92% | No, 0 of 5 reach it |
| Released script, random split | 400 segments | 98.75% to 99.75% | Yes |
| Released script, chronological split | 400 segments | 97.75% to 99.25% | No, closest two are 0.25 pp below |

The three datasets differ in several ways at once, so the comparison shows that the construction of the dataset matters but not which property matters. The note lists what was and was not isolated.

## Datasets

The ten CWRU recordings are downloaded from the CWRU Bearing Data Center (files 97, 105, 118, 130, 144, 156, 169, 185, 209, 222). The data itself is not versioned. Fingerprints (md5 of `x_train.npy`) identify the datasets that were used:

| Dataset | md5 of `x_train.npy` |
|---|---|
| Released script, random split (one random draw) | `d47058ad773a89136f06b8b32a0dcbfb` |
| Released script, chronological split (deterministic) | `4cbf2a1c3a9b909d2161c5d944ce8cc7` |

The random-split fingerprint identifies the one draw used here; building the dataset again gives a different draw. The fingerprint of the chronological dataset is also recorded in `cwru_bnas_chrono_header.txt`, written by the run itself.

## Reproducing this

Scripts are in [`scripts/`](./scripts/):

- `build_numpy_dataset_chronological.py` - BearingNAS's `build_numpy_dataset.py` with exactly two lines removed (the segment shuffle). The random-split dataset comes from BearingNAS's own `build_numpy_dataset.py`, run unmodified.
- `cwru_bearingnas_dataset_repeats_OFFICIAL.py` - the five repeats on the random-split dataset (data folder set inside the file).
- `cwru_dataset_variant_repeats_OFFICIAL.py` - the same five repeats, generalized: `--data-dir <folder>` and `--tag <name>`. Use this one for new variants. It writes `cwru_<tag>_header.txt` with the dataset shapes, segments per class and fingerprint.

```bash
python3 cwru_dataset_variant_repeats_OFFICIAL.py --data-dir <folder with the four .npy files> --tag <name>
```

The plain official `GatewayNAS.py` must sit in the same folder, with a link to `stm32tflm`; the script aborts if the file has a `split` parameter. Logs, per-repeat folders and trained models are not versioned.

## Status

Complete for the three datasets above. Variants that would isolate the other factors (drive-end channel, resampled Normal recording) have not been run.
