# GatewayNAS Reproduction and Extension

Reproduction and hardware validation of GatewayNAS (Garavagno et al., "Searching Neural Architectures for Sensor Nodes on IoT Gateways," IEEE Internet of Things Journal, vol. 12, no. 21, 2025), on a NUCLEO-F401RE board (STM32F401RET6), followed by an original algorithm audit and several independent extensions.

This README is a short index. Each area of work has its own folder with its own detail; open the one relevant to what you're looking for.

## Areas of work

| Area | What it covers | Status | Where |
|---|---|---|---|
| Paper reproduction | Tables IV, V, VI, VII, VIII of the paper, on real hardware | VWW/CIFAR-10/Melanoma complete; CWRU partly explained (it depends on how the dataset is built, see the last row); Table VI/VII blocked on hardware | [`docs/reproduction_status.md`](docs/reproduction_status.md), [`docs/tables/`](docs/tables/) |
| Algorithm audit | Line-by-line comparison of Algorithms 1-3 against the official code; 12 findings | Complete | [`docs/algorithm-audit/`](docs/algorithm-audit/) |
| Evaluation-noise investigation (Policy B) | Tests whether averaging independent short runs improves on the official single-run evaluation; also whether fixing the seed makes it more reliable (Finding A.2) | Concluded, both negative, fully documented | [`docs/phase3-evaluation-policy/`](docs/phase3-evaluation-policy/) |
| Fixed-architecture reproduction checks | Trains the paper's own published architecture directly (no search), official code only, 5 repeats per dataset. First round: the three image datasets follow the official script's final-training settings (batch 16, 30% validation split), CWRU follows the paper's text | Complete, four datasets | [`docs/official-fixed-architecture/`](docs/official-fixed-architecture/) |
| Final-training settings of the paper's text | Re-runs the three image checks with the paper's text (batch 128, 10% validation split) instead of the official script's settings, and compares the two repeat by repeat | Complete | [`docs/official-fixed-architecture-corrected/`](docs/official-fixed-architecture-corrected/) |
| CWRU dataset construction | Same architecture, code and training on datasets built by the script released with BearingNAS (random split and chronological split), against the dataset built from the paper's text | Complete; variants isolating the sensor channel and the Normal recording not run | [`docs/official-fixed-architecture-cwru-bearingnas/`](docs/official-fixed-architecture-cwru-bearingnas/) |
| Paper's architectures, paper's own protocol | Trains the paper's architectures directly, 3 runs per dataset on all four datasets, following the paper's text (min-max cell, augmentation, batch 128, 10% validation) and testing the int8 model; CWRU int8 loss analysed | Complete | [`docs/paper-protocol-reproduction/`](docs/paper-protocol-reproduction/) |
| Improvement: search criterion (H0) and search patience (H2) | H0: does the official search criterion (maximum validation accuracy over 3 epochs) rank candidates like full training? 20 candidates on Melanoma and on CWRU, TSE-based criteria compared. H2: does tolerating failed doubling rounds in the greedy search improve the selected cell? Paired simulation on both datasets | H0: passes 1 and 2 (Melanoma) and pass 1 (CWRU), 3 trainings per candidate, preliminary. H2: Melanoma and CWRU done, not supported as an improvement | [`docs/improvement-h0-search-criterion/`](docs/improvement-h0-search-criterion/) |
| Improvement: int8 input conversion (H3, steps 1 to 5) | Diagnosis of the int8 accuracy loss on CWRU: separates truncation, rounding and clipping in the input conversion of the official test routine, on the same trained models | Steps 1 to 5 complete (one cell, 3 models): the loss comes from truncating the input, not from the int8 network; the model is sensitive to the input mean level at the scale of one input level; train and test windows come from the same 10 recordings, the window statistics retain class-discriminative information across temporal portions of the same recordings, while the float network maintains high accuracy on the chronological split; on the NUCLEO-F401RE (validation mode) the board reproduces the PC result exactly for each input conversion | [`docs/improvement-h3-int8-input-conversion/`](docs/improvement-h3-int8-input-conversion/) |

## Repository structure

- [`docs/reproduction_status.md`](docs/reproduction_status.md) - full dated log of every step, decision, and deviation in the paper reproduction, including confidence levels.
- [`docs/tables/`](docs/tables/) - final reproduced tables (IV, V) from the paper reproduction, and the CWRU search runs of Table VIII (`table_VIII.md`).
- [`docs/algorithm-audit/`](docs/algorithm-audit/) - the 12-finding audit of Algorithms 1-3, the C.2 crash-bug fix, and supporting scripts.
- [`docs/phase3-evaluation-policy/`](docs/phase3-evaluation-policy/) - the evaluation-averaging (Policy B) investigation, full arc from hypothesis to corrected negative result, and the seed-control test (Finding A.2).
- [`docs/official-fixed-architecture/`](docs/official-fixed-architecture/) - fixed-architecture reproduction checks using only the official paper and official code, per dataset (first round).
- [`docs/official-fixed-architecture-corrected/`](docs/official-fixed-architecture-corrected/) - the same checks on the three image datasets with the final-training settings of the paper's text, compared repeat by repeat with the first round.
- [`docs/official-fixed-architecture-cwru-bearingnas/`](docs/official-fixed-architecture-cwru-bearingnas/) - CWRU checks with the datasets built by BearingNAS's released script, with scripts and dataset fingerprints.
- [`docs/paper-protocol-reproduction/`](docs/paper-protocol-reproduction/) - the paper's architectures trained under the paper's own protocol (3 runs per dataset, int8 and float test), with scripts, raw results and the CWRU int8 analysis.
- [`docs/improvement-h0-search-criterion/`](docs/improvement-h0-search-criterion/) - first studies of my own improvement programme: H0 (replay of the official search evaluation against full training, Melanoma and CWRU) and H2 (patience in the greedy search, Melanoma and CWRU), with scripts, raw results and analyses.
- [`docs/improvement-h3-int8-input-conversion/`](docs/improvement-h3-int8-input-conversion/) - H3, steps 1 to 5: diagnosis of the int8 accuracy loss on CWRU, of the sensitivity to the input mean level, of the window statistics through time of the network on a chronological split and of the board result on the NUCLEO-F401RE, with scripts, raw results and analysis.
- [`src/`](src/) - reproduction scripts: `prepare_cwru.py` (CWRU raw `.mat` to `.npy` pipeline), `patch_stratified_split_v3.py`/`v4.py` (fixes applied to the official `GatewayNAS.py`), plus earlier VWW/image-path scripts.
- [`results/`](results/) - per-run archives (`run1_3epochs/` through `run6_full_paper_config/`): resulting architecture, TFLite model where preserved, and the exact modified `GatewayNAS.py`/`search_with_time_series.py` used for that run.
- [`configs/`](configs/) - NAS hardware constraint configs per dataset.
- [`models/`](models/) - saved models per dataset.

## Attribution

Builds on the official GatewayNAS repository (https://github.com/AndreaMattiaGaravagno/GatewayNAS) by Andrea Mattia Garavagno et al., released under CC-BY 4.0. Modified files (`GatewayNAS.py` variants, `results/*/`) retain that license; changes are documented inline and in `docs/reproduction_status.md`.
