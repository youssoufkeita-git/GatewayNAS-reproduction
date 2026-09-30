# Fixed-Architecture Reproduction Check (Official Code Only)

Separate line of work, started after an in-person meeting with Dr. Rout, distinct from the audit (`../algorithm-audit/`) and the Policy B/seed-control investigation (`../phase3-evaluation-policy/`). Uses none of this project's own corrections or reconstructions.

## Read this first

**[`GatewayNAS_Fixed_Architecture_VWW_Check.md`](./GatewayNAS_Fixed_Architecture_VWW_Check.md)** - the note (renders directly on GitHub). A Word copy (`.docx`) is also included for offline reading, same content.

## The question

Dr. Rout's instruction: do not let Algorithm 1-3 search run. Fix the architecture to whatever the paper itself reports for a given dataset, not whatever this project's own search found, and train it directly with the plain official code, repeated several times, to see the result. This isolates one variable: does the accuracy gap to the paper come from the search finding a different architecture, or does even the paper's own architecture fall short when trained here?

## Result so far (VWW, k=8,c=3, 5 repeats)

Mean test accuracy 74.96% (spread 1.38pp, std 0.58pp) against the paper's claimed 78.3%. RAM (31,744 B) and Flash (19,240 B) measured on the actual deployed model match the paper's own claimed values for this architecture almost exactly (31,744 B and ~19,251 B respectively) - the architecture and quantized model structure appear to match the paper's own closely, narrowing the likely source of the gap toward training protocol or data rather than a structural or measurement difference. Full detail, protocol, and caveats in the note above.

## Reproducing this

Scripts are in [`scripts/`](./scripts/): the plain official `GatewayNAS.py` (confirmed, at the start of every run, to have no `split` parameter - this is deliberately NOT the stratified version used elsewhere in this project), a symlink to `stm32tflm`, and the repeat scripts (`vww_paper_architecture_repeats_OFFICIAL.py` for the first 2 repeats, `vww_paper_architecture_repeat3.py` and `vww_paper_architecture_repeat4_5.py` continuing the same series to 5 total). Each repeat's outputs are saved to its own `repeat_N/` folder.

This folder is kept isolated from every other script location in this project specifically to avoid a real mix-up already hit once: a working copy of `GatewayNAS.py` silently getting replaced by the stratified version built for other experiments. Always verify with `grep -n "def load_images_train_and_val" GatewayNAS.py` before running - it must show `(self, batch_size, cache)`, no `split` parameter.

## Status

Data collection complete for VWW only. Extending to CIFAR-10, Melanoma, or CWRU under the same protocol is an open decision pending discussion with Dr. Rout.
