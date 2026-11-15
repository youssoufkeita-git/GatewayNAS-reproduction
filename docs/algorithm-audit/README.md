# Algorithm 1-3 Audit

Line-by-line audit of the official GatewayNAS code against the published
pseudocode of Algorithms 1 (search-space creation), 2 (search-space
cropping), and 3 (search strategy). Reproduction-fidelity audit (phase 2 of
the thesis trajectory: reproduce → audit → improve).

## Read this first

**[`GatewayNAS_Algorithms1-3_Audit_Note.md`](./GatewayNAS_Algorithms1-3_Audit_Note.md)**
— the full note, renders directly on GitHub.

A Word copy (`GatewayNAS_Algorithms1-3_Audit_Note.docx`) is also included for
offline reading — same content.

## Headline findings

12 findings across the three algorithms, each classified as either a
**fidelity bug** (code doesn't match the paper) or a **structural weakness**
(the published method's own limitation — raw material for Phase 3). Most
relevant to Deepak's directive: **Finding A.1** (evaluation noise in
Algorithm 3) is the structural weakness that motivated the entire Phase 3
investigation in [`../phase3-evaluation-policy/`](../phase3-evaluation-policy/).

Two confirmed bugs worth flagging on their own: a reproducible crash in
Algorithm 2 (Finding C.2) when its pre-cropping budget is exhausted, and a
systematic off-by-one undercount in the same algorithm (Finding C.1),
independently confirmed both by re-implementation (5,000 trials) and by
executing the real, unmodified method directly (500 trials).

Follow-up tests: Finding A.1 was tested as Policy B and Finding A.2 (seed
control) as a separate three-step measurement; both are negative and are
documented in [`../phase3-evaluation-policy/`](../phase3-evaluation-policy/)
(A.2: [`A2_Seed_Control_Note.md`](../phase3-evaluation-policy/A2_Seed_Control_Note.md)).
The A.2 scripts sit there, next to the stratified `GatewayNAS.py` they need;
the `GatewayNAS.py` of this folder is the plain official file.

## Reproducing the findings

All scripts are self-contained (the official, unmodified `GatewayNAS.py` is
included) and were re-verified from a clean directory before this was
shared:

- `compare_algo3.py`, `compare_algo3_factorial.py` — Part A (Algorithm 3)
- `test_xi_mem_mechanism.py` — Part B (Algorithm 1)
- `compare_algo2_5000trials.py`, `test_real_offbyone.py`, `test_real_crash.py` — Part C (Algorithm 2)

See the note's "Verification Note" section for the exact methodology (real
methods executed directly, not re-transcribed, wherever a claim concerns the
official code's own behaviour).
