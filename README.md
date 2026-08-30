# GatewayNAS Reproduction — Status Summary

Reproduction of Garavagno et al., "Searching Neural Architectures for
Sensor Nodes on IoT Gateways," IEEE Internet of Things Journal, vol. 12,
no. 21, 2025. Target board: NUCLEO-F401RE (STM32F401RET6).

Full run-by-run detail, dated entries, and raw reasoning trail are in
[`docs/reproduction_status.md`](docs/reproduction_status.md). This file
is a structured summary for a quicker read.

---

## Table IV (VWW, CIFAR-10, Melanoma) — ✅ COMPLETE

Reproduced successfully. Cross-accuracy 100% on all three datasets
against the target microcontrollers evaluated in the paper.

| Dataset | Architecture (k,c) | Accuracy | Latency |
|---|---|---|---|
| VWW | (7,2) | 76.14% | 74.478 ms |
| CIFAR-10 | (15,4) | 71.18% | 112.269 ms |
| Melanoma | (12,5) | 92.10% | 72.535 ms |

Full detail: [`docs/tables/table_IV.md`](docs/tables/table_IV.md).

**One open, non-blocking item**: an earlier, untraced note had listed
VWW accuracy as 76.5%. Traced back to the raw training log
(`0.761384787194441`), the correct value is 76.14%. The 76.5% figure has
no traceable source and is discarded.

## Table V (VWW state-of-the-art comparison) — ✅ COMPLETE

Reproduced. Detail: [`docs/tables/table_V.md`](docs/tables/table_V.md).

## Table VI/VII (Raspberry Pi energy/time budgets) — ⏳ BLOCKED

Not started. Requires a Raspberry Pi and a power meter, requested from
the Sensing & Computing Lab (contact: Akshay Padi), not yet received.

## Table VIII (CWRU bearing fault diagnosis) — ⏳ IN PROGRESS, gap unresolved

### The core problem: no published preprocessing protocol

GatewayNAS's paper text and official code give the search/training
hyperparameters and hardware constraints for the CWRU experiment, but
**neither specifies how the CWRU dataset itself was prepared** — no
sensor selection, load condition, class definition, segment length, or
train/test split is given anywhere. The official code
(`search_with_time_series.py`) only expects pre-made `.npy` files; no
script to produce them is included in the repository.

We reconstructed a protocol via numerical corroboration with the
authors' more recent BearingNAS paper (arXiv:2607.18287, IEEE COINS
2026), which cites GatewayNAS directly and reports matching figures
(99.50% accuracy, RAM ratio implying ~13.5 KiB — matching GatewayNAS's
Table VIII value almost exactly). Protocol used: 10 classes, Drive-End
sensor, 0 HP / 1797 rpm load, 512-sample non-overlapping segments,
downsampled to 12 kHz. **This is corroborated, not literally confirmed**
— no sentence in either paper states the protocol was reused verbatim.

One deviation was forced by the real data: the paper's implied "200
segments per class, balanced" is impossible from the actual CWRU Normal
baseline recording (only 5.08s long vs. ~10.1-10.2s for fault
recordings), yielding at most 119 non-overlapping segments for that
class. We used 119/class uniformly (computed dynamically, not hardcoded)
to preserve both "non-overlapping" and "balanced," at the cost of the
literal number 200.

### Two real bugs found and fixed in the official code

1. **`epochs_to_evaluate` hardcoded to 3** for every dataset type
   (`GatewayNAS.py` line 20), contradicting the paper's text, which
   states 50 epochs specifically for time-series search.
2. **Validation split not stratified by class, and not fixed across
   search candidates** — each candidate architecture was compared on a
   different, uncontrolled validation partition drawn fresh (no seed)
   on every call. Same class of bug previously found and fixed on VWW
   (unstratified `image_dataset_from_directory` split), which had
   caused a 76%→60% accuracy regression there.

Patches: [`src/patch_stratified_split_v3.py`](src/patch_stratified_split_v3.py) (single fixed stratified
split) and [`src/patch_stratified_split_v4.py`](src/patch_stratified_split_v4.py) (extends v3 to two
separate splits — 30% during search, 10% during final training, per the
paper's exact text, which the single-split version had missed).

### Seven ablation runs completed

Systematically tested every parameter where the paper's text and the
official code diverge, holding everything else fixed:

| Run | epochs_to_evaluate | Validation split | Final batch size | Data | Architecture | Accuracy |
|---|---|---|---|---|---|---|
| 1 | 3 | unstratified | 512 | raw | (2,6) | 92.08% |
| 2 | 50 | unstratified | 512 | raw | (4,6) | 88.75% |
| 3 | 3 | stratified, 10%/10% | 512 | raw | (1,1) | 57.08% |
| 4 | 50 | stratified, 10%/10% | 512 | raw | (4,4) | 91.67% |
| 6 | 50 | stratified, 30%/10% | 128 | raw | (8,4) | 91.67% |
| 5 | 50 | stratified, 30%/10% | 128 | **normalized [0,1]** | (9,5) | 86.25% |

Published Table VIII (not reproduced, shown for reference):
architecture (6,4), 99.5% accuracy, 13.5 KiB RAM.

*(Run 6's `.json`/`.tflite` result files were lost to an archiving
error before being committed — the model was overwritten by Run 5
before being copied out. The exact code used for Run 6 is preserved in
[`results/run6_full_paper_config/`](results/run6_full_paper_config/); the numeric result above is
transcribed directly from the run's terminal log at the time.)*

### Conclusion so far

Across all seven runs, accuracy ranges 57%-92% and no run reproduces
either the published architecture (6,4) or the 99.5% accuracy. The
methodologically strongest, most paper-aligned runs (4, 6, 5) cluster in
the 86-92% band regardless of which combination of corrections is
applied. This is a working pattern across 7 single runs (n=1 per
condition, no repeated-seed statistical comparison), not a proven
result.

**Working conclusion**: the search/training hyperparameters audited
against the paper (epochs, validation handling, split ratios, batch
size, input normalization) do not appear to be the dominant factor
behind the remaining gap. The strongest remaining candidate is the CWRU
dataset construction protocol itself — the one part of the pipeline
never confirmed by an authoritative source, only corroborated.

### What's next

Investigating the dataset construction protocol more directly is the
priority, since ablating our own assumptions about training/search has
reached diminishing returns without an authoritative reference to check
against.

---

## Repository structure

- [`docs/reproduction_status.md`](docs/reproduction_status.md) — full dated log of every step, decision,
  and deviation, including confidence levels.
- [`docs/tables/`](docs/tables/) — final reproduced tables (IV, V).
- [`src/`](src/) — our scripts: [`prepare_cwru.py`](src/prepare_cwru.py) (CWRU raw `.mat` → `.npy`
  pipeline), [`patch_stratified_split_v3.py`](src/patch_stratified_split_v3.py) /
  [`patch_stratified_split_v4.py`](src/patch_stratified_split_v4.py) (fixes applied to the official
  `GatewayNAS.py`), plus earlier VWW/image-path scripts.
- [`results/`](results/) (`run1_3epochs/` through `run6_full_paper_config/`) — per-run archives: resulting architecture,
  TFLite model (where preserved), and the exact modified `GatewayNAS.py`
  / `search_with_time_series.py` used for that run.
- [`configs/`](configs/) — NAS hardware constraint configs per dataset.

## Attribution

Builds on the official GatewayNAS repository
(https://github.com/AndreaMattiaGaravagno/GatewayNAS) by Andrea Mattia
Garavagno et al., released under CC-BY 4.0. Modified files
(`GatewayNAS.py` variants under `results/*/`) retain that license;
changes are documented inline and in [`docs/reproduction_status.md`](docs/reproduction_status.md).
