# Fixed-Architecture Reproduction Check (Official Code Only)

Separate line of work, distinct from the audit (`../algorithm-audit/`) and the Policy B/seed-control investigation (`../phase3-evaluation-policy/`). Uses none of this project's own corrections, only the plain official paper and official code. The CWRU data, which the official repository does not ship, was built with this project's own script (`src/prepare_cwru.py`).

## Read this first

- **[`GatewayNAS_Fixed_Architecture_VWW_Check.md`](./GatewayNAS_Fixed_Architecture_VWW_Check.md)** - Visual Wake Words, (k=8,c=3), 5 repeats.
- **[`GatewayNAS_Fixed_Architecture_CIFAR10_Check.md`](./GatewayNAS_Fixed_Architecture_CIFAR10_Check.md)** - CIFAR-10, (k=13,c=4), 5 repeats.
- **[`GatewayNAS_Fixed_Architecture_Melanoma_Check.md`](./GatewayNAS_Fixed_Architecture_Melanoma_Check.md)** - Melanoma Skin Cancer, (k=9,c=4), 5 repeats.
- **[`GatewayNAS_Fixed_Architecture_CWRU_Check.md`](./GatewayNAS_Fixed_Architecture_CWRU_Check.md)** - CWRU bearing fault diagnosis, (k=6,c=4), 5 repeats.

All four render directly on GitHub. A Word copy (`.docx`) of each is also included for offline reading, same content.

Follow-up work, in separate folders so that nothing here is overwritten:

- **[`../official-fixed-architecture-corrected/`](../official-fixed-architecture-corrected/)** - the three image checks re-run with the final-training settings of the paper's text.
- **[`../official-fixed-architecture-cwru-bearingnas/`](../official-fixed-architecture-cwru-bearingnas/)** - CWRU with the datasets built by BearingNAS's released script.

## The question

For each dataset, Algorithm 1-3 search is not run. The architecture is fixed directly to whatever the paper itself reports for that dataset, not whatever this project's own search found, and trained directly with the plain official code, repeated several times. This isolates one variable: does the accuracy gap to the paper come from the search finding a different architecture, or does even the paper's own architecture fall short when trained here?

## Results, all four datasets (first round)

| Dataset | Architecture | Mean accuracy | Range | Spread | Paper's value | Paper's value inside the range? |
|---|---|---|---|---|---|---|
| VWW | (k=8,c=3) | 74.96% | 74.23% - 75.60% | 1.38 pp | 78.3% | No - 0 of 5 repeats reach it |
| CIFAR-10 | (k=13,c=4) | 70.43% | 69.37% - 71.32% | 1.95 pp | 70.9% | Yes - 2 of 5 repeats exceed it |
| Melanoma | (k=9,c=4) | 90.98% | 90.80% - 91.40% | 0.60 pp | 90.0% | Below - 5 of 5 repeats exceed it |
| CWRU | (k=6,c=4) | 94.00% | 86.25% - 97.92% | 11.67 pp | 99.5% | No - 0 of 5 repeats reach it |

Four distinct patterns across four datasets, using the same method each time (fixed architecture, official code, five repeats). On VWW the paper's value is never reached, with a tight spread; on CIFAR-10 it falls inside the natural spread of outcomes; on Melanoma every repeat exceeds it; on CWRU it is never reached either, but with by far the widest spread of the four, consistent with CWRU's much smaller validation set (about 95 segments). This is more consistent with something specific to each dataset than with a general property of the fixed-architecture protocol itself.

On VWW, CIFAR-10, and Melanoma, Flash measured on the actual deployed model matches the paper's own claimed value almost exactly (within 37 bytes or less). RAM matches almost exactly on VWW and CIFAR-10, but on Melanoma the measured RAM is exactly half the paper's claimed value, an unexplained discrepancy. CWRU has no literal paper Flash or RAM figure to compare against; the only available reference is a corroborated estimate, not a Table VIII value. Full detail, protocol, and caveats are in each note above.

Final-training settings: for the three image datasets this round used the settings of the official script `search_with_images.py` (batch size 16, 30% validation split). The paper's text states different ones (batch size 128, 10% validation split), and the CWRU check of this round followed the paper's text. The three image checks were re-run with the paper's text and are compared repeat by repeat in [`../official-fixed-architecture-corrected/`](../official-fixed-architecture-corrected/). The CWRU result depends strongly on how the dataset is built; see [`../official-fixed-architecture-cwru-bearingnas/`](../official-fixed-architecture-cwru-bearingnas/).

## Reproducing this

Scripts are in [`scripts/`](./scripts/): the plain official `GatewayNAS.py` (confirmed, at the start of every run, to have no `split` parameter - this is deliberately NOT the stratified version used elsewhere in this project), a symlink to `stm32tflm`, and the repeat scripts per dataset (`vww_paper_architecture_repeats_OFFICIAL.py` / `repeat3.py` / `repeat4_5.py` for VWW; `cifar10_paper_architecture_repeats_OFFICIAL.py` / `repeat3_5.py` for CIFAR-10; `melanoma_paper_architecture_repeats_OFFICIAL.py` / `repeat3_5.py` for Melanoma; `cwru_paper_architecture_repeats_OFFICIAL.py` / `repeat3_5.py` for CWRU). Each repeat's outputs are saved to its own `repeat_N/`-style folder, prefixed per dataset so nothing overwrites.

This folder is kept isolated from every other script location in this project specifically to avoid a real mix-up already hit once: a working copy of `GatewayNAS.py` silently getting replaced by the stratified version built for other experiments. Always verify with `grep -n "def load_images_train_and_val" GatewayNAS.py` before running - it must show `(self, batch_size, cache)`, no `split` parameter.

## Status

First round complete: all four datasets, five repeats each. The follow-up on the final-training settings is complete; the CWRU dataset follow-up is complete for the variants listed in its own README.
