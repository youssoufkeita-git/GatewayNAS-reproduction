# Fixed-Architecture Reproduction Check (Official Code Only)

Separate line of work, distinct from the audit (`../algorithm-audit/`) and the Policy B/seed-control investigation (`../phase3-evaluation-policy/`). Uses none of this project's own corrections or reconstructions, only the plain official paper and official code.

## Read this first

- **[`GatewayNAS_Fixed_Architecture_VWW_Check.md`](./GatewayNAS_Fixed_Architecture_VWW_Check.md)** - Visual Wake Words, (k=8,c=3), 5 repeats.
- **[`GatewayNAS_Fixed_Architecture_CIFAR10_Check.md`](./GatewayNAS_Fixed_Architecture_CIFAR10_Check.md)** - CIFAR-10, (k=13,c=4), 5 repeats.
- **[`GatewayNAS_Fixed_Architecture_Melanoma_Check.md`](./GatewayNAS_Fixed_Architecture_Melanoma_Check.md)** - Melanoma Skin Cancer, (k=9,c=4), 5 repeats.

All three render directly on GitHub. A Word copy (`.docx`) of each is also included for offline reading, same content.

## The question

For each dataset, Algorithm 1-3 search is not run. The architecture is fixed directly to whatever the paper itself reports for that dataset, not whatever this project's own search found, and trained directly with the plain official code, repeated several times. This isolates one variable: does the accuracy gap to the paper come from the search finding a different architecture, or does even the paper's own architecture fall short when trained here?

## Results so far

| Dataset | Architecture | Repeats | Mean accuracy | Range | Paper's value | Paper's value inside the range? |
|---|---|---|---|---|---|---|
| VWW | (k=8,c=3) | 5 | 74.96% | 74.23% - 75.60% | 78.3% | No - 0 of 5 repeats reach it |
| CIFAR-10 | (k=13,c=4) | 5 | 70.43% | 69.37% - 71.32% | 70.9% | Yes - 2 of 5 repeats exceed it |
| Melanoma | (k=9,c=4) | 5 | 90.98% | 90.80% - 91.40% | 90.0% | Below - 5 of 5 repeats exceed it |

Three distinct patterns across three datasets, using the identical protocol each time. On VWW the paper's value is never reached; on CIFAR-10 it falls inside the natural spread of outcomes; on Melanoma every repeat exceeds it. This is more consistent with something specific to each dataset than with a general property of the fixed-architecture protocol itself.

On all three datasets, Flash measured on the actual deployed model matches the paper's own claimed value almost exactly (within 37 bytes on CIFAR-10 and Melanoma, within 11 bytes on VWW). RAM matches almost exactly on VWW and CIFAR-10, but on Melanoma the measured RAM is exactly half the paper's claimed value, an unexplained discrepancy noted in that dataset's note. Full detail, protocol, and caveats are in each note above.

CWRU is planned next, under the same protocol; it requires a separate script (time series, a different official entry point, 500-epoch final training per the paper) and has not yet started.

## Reproducing this

Scripts are in [`scripts/`](./scripts/): the plain official `GatewayNAS.py` (confirmed, at the start of every run, to have no `split` parameter - this is deliberately NOT the stratified version used elsewhere in this project), a symlink to `stm32tflm`, and the repeat scripts per dataset (`vww_paper_architecture_repeats_OFFICIAL.py` / `repeat3.py` / `repeat4_5.py` for VWW; `cifar10_paper_architecture_repeats_OFFICIAL.py` / `repeat3_5.py` for CIFAR-10; `melanoma_paper_architecture_repeats_OFFICIAL.py` / `repeat3_5.py` for Melanoma). Each repeat's outputs are saved to its own `repeat_N/`-style folder, prefixed per dataset so nothing overwrites.

This folder is kept isolated from every other script location in this project specifically to avoid a real mix-up already hit once: a working copy of `GatewayNAS.py` silently getting replaced by the stratified version built for other experiments. Always verify with `grep -n "def load_images_train_and_val" GatewayNAS.py` before running - it must show `(self, batch_size, cache)`, no `split` parameter.

## Status

VWW, CIFAR-10, and Melanoma complete, five repeats each. CWRU planned next, under the same protocol.
