# Fixed-Architecture Reproduction Check (Official Code Only)

Separate line of work, distinct from the audit (`../algorithm-audit/`) and the Policy B/seed-control investigation (`../phase3-evaluation-policy/`). Uses none of this project's own corrections or reconstructions, only the plain official paper and official code.

## Read this first

- **[`GatewayNAS_Fixed_Architecture_VWW_Check.md`](./GatewayNAS_Fixed_Architecture_VWW_Check.md)** - Visual Wake Words, (k=8,c=3), 5 repeats.
- **[`GatewayNAS_Fixed_Architecture_CIFAR10_Check.md`](./GatewayNAS_Fixed_Architecture_CIFAR10_Check.md)** - CIFAR-10, (k=13,c=4), 5 repeats.

Both render directly on GitHub. A Word copy (`.docx`) of each is also included for offline reading, same content.

## The question

For each dataset, Algorithm 1-3 search is not run. The architecture is fixed directly to whatever the paper itself reports for that dataset, not whatever this project's own search found, and trained directly with the plain official code, repeated several times. This isolates one variable: does the accuracy gap to the paper come from the search finding a different architecture, or does even the paper's own architecture fall short when trained here?

## Results so far

| Dataset | Architecture | Repeats | Mean accuracy | Range | Paper's value | Paper's value inside the range? |
|---|---|---|---|---|---|---|
| VWW | (k=8,c=3) | 5 | 74.96% | 74.23% - 75.60% | 78.3% | No - 0 of 5 repeats reach it |
| CIFAR-10 | (k=13,c=4) | 5 | 70.43% | 69.37% - 71.32% | 70.9% | Yes - 2 of 5 repeats exceed it |

On both datasets, RAM and Flash measured on the actual deployed model match the paper's own claimed values for the same architecture almost exactly (VWW: 31,744 B / 19,240 B measured vs. 31,744 B / ~19,251 B claimed; CIFAR-10: 22,016 B / 66,736 B measured vs. 22,016 B / ~66,765 B claimed, the RAM figure an exact match). The architecture and quantized model structure appear to match the paper's own closely on both datasets, narrowing the likely source of the VWW gap toward training protocol or data rather than a structural or measurement difference.

The contrast between the two datasets is itself the central finding so far: the same protocol reproduces cleanly on CIFAR-10 but not on VWW. Full detail, protocol, and caveats are in each note above.

Melanoma is currently running under the same protocol; CWRU is planned next.

## Reproducing this

Scripts are in [`scripts/`](./scripts/): the plain official `GatewayNAS.py` (confirmed, at the start of every run, to have no `split` parameter - this is deliberately NOT the stratified version used elsewhere in this project), a symlink to `stm32tflm`, and the repeat scripts per dataset (`vww_paper_architecture_repeats_OFFICIAL.py` / `repeat3.py` / `repeat4_5.py` for VWW; `cifar10_paper_architecture_repeats_OFFICIAL.py` / `repeat3_5.py` for CIFAR-10). Each repeat's outputs are saved to its own `repeat_N/`-style folder, prefixed per dataset so nothing overwrites.

This folder is kept isolated from every other script location in this project specifically to avoid a real mix-up already hit once: a working copy of `GatewayNAS.py` silently getting replaced by the stratified version built for other experiments. Always verify with `grep -n "def load_images_train_and_val" GatewayNAS.py` before running - it must show `(self, batch_size, cache)`, no `split` parameter.

## Status

VWW and CIFAR-10 complete, five repeats each. Melanoma in progress. CWRU planned next, under the same protocol.
