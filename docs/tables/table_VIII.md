# Table VIII - GatewayNAS Reproduction (CWRU search runs)

## Purpose

This file records, in one place and with the precise values, the six completed searches of the reproduction of Table VIII of the GatewayNAS paper (CWRU, time series). The reasoning behind each run is in `docs/reproduction_status.md`, in the sections named below. Paper reference values are kept separate from locally measured results.

## Scope: searches, not fixed-architecture repeats

Every run in this file is a search: GatewayNAS looked for the architecture itself, and the architectures it found differ from the paper's (6, 4). This is a different experiment from the fixed-architecture checks, where (6, 4) is imposed and trained directly, five times, without any search. The two series are never pooled: "Run N" always means one of these searches, and "repeat N" one of the fixed-architecture trainings.

The value 86.25% appears in both series, and they must not be confused: it is Run 5 here (architecture (9, 5), normalized data), and it is also the lowest of the five fixed-architecture repeats on the same dataset (architecture (6, 4), raw data). In both cases it is 207 of 240 test segments classified correctly, a coincidence between two different experiments.

## Paper reference (not measured here)

- Architecture (k=6, c=4), test accuracy 99.5%.
- The paper gives no Flash, RAM, latency or MACC figure for this row.

## Dataset

Built by this project (`src/prepare_cwru.py`): drive-end sensor, 0 HP (1797 rpm), 10 classes, segments of 512 samples at 12 kHz (the Normal recording is downsampled from 48 kHz), 119 segments per class (1,190 in total), stratified random 80/20 split with seed 42, so 950 training and 240 test segments. All six searches used this dataset. Run 5 used a copy normalized to [0, 1] with min-max statistics taken from the training set; the other runs used raw data.

## Results of the six searches

| Run | epochs_to_evaluate | Validation split (search / final) | Final batch size | Input data | Architecture found | Search time | Test accuracy |
|---|---|---|---|---|---|---|---|
| 1 | 3 | unstratified, single | 512 | raw | (2, 6) | 37 min 16 s | 92.08% |
| 2 | 50 | unstratified, single | 512 | raw | (4, 6) | 2 h 05 min 50 s | 88.75% |
| 3 | 3 | stratified, 10% / 10% | 512 | raw | (1, 1) | about 40 min | 57.08% |
| 4 | 50 | stratified, 10% / 10% | 512 | raw | (4, 4) | 1 h 59 min 40 s | 91.67% |
| 5 | 50 | stratified, 30% / 10% | 128 | min-max [0, 1] | (9, 5) | 1 h 42 min 19 s | 86.25% |
| 6 | 50 | stratified, 30% / 10% | 128 | raw | (8, 4) | 1 h 10 min 19 s | 91.67% |

Run 6 is the most paper-aligned configuration of the series (search with 50 epochs per candidate, 30% validation split during the search and 10% during final training, final batch size 128). Run 5 is defined relative to Run 6, since it changes only the input normalization, although its section comes first in the log. Runs 4 and 6 give the same accuracy with different architectures.

## Where each run is documented

All in `docs/reproduction_status.md`, under these section titles: "Table VIII - CWRU - Run 1 results", "Run 2 (ablation: epochs_to_evaluate = 50)", "Run 3 (stratified split, epochs_to_evaluate = 3)", "Run 4 (stratified fixed split + epochs_to_evaluate = 50)", "Run 5 (min-max normalization ablation)", "Run 6 (full paper-aligned config)", and the section "Pipeline Audit" that precedes Run 5 and Run 6.

## What is archived

`results/run6_full_paper_config/` holds the exact modified scripts of Run 6 (`GatewayNAS_used.py` and `search_with_time_series_used.py`). The resulting architecture file and the trained model of Run 6 are not archived in this repository; the values above come from the run log in `docs/reproduction_status.md`.

## Reading of the series

Each condition is a single search, so differences between runs cannot be separated from search-to-search noise. Across the six searches the accuracy ranges from 57.08% to 92.08%; five of the six lie between 86.25% and 92.08%. No run reproduces the published (6, 4) architecture or approaches 99.5%.

## Later work on the same dataset and architecture

- [`../official-fixed-architecture/`](../official-fixed-architecture/) - five repeats of the paper's own architecture (6, 4) trained directly on this dataset: 86.25% to 97.92%.
- [`../official-fixed-architecture-cwru-bearingnas/`](../official-fixed-architecture-cwru-bearingnas/) - the same architecture and training on datasets built by the script released with BearingNAS: 97.75% to 99.75%.
