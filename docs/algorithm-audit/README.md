# GatewayNAS — Algorithms 1-3 Audit

Line-by-line audit of the search-space generation, cropping, and search
strategy implemented in the official GatewayNAS repository
([AndreaMattiaGaravagno/GatewayNAS](https://github.com/AndreaMattiaGaravagno/GatewayNAS)),
compared against Algorithms 1, 2, and 3 as published in Garavagno et al.,
*"Searching Neural Architectures for Sensor Nodes on IoT Gateways,"*
IEEE Internet of Things Journal, vol. 12, no. 21, 2025.

This is a reproduction-fidelity audit (phase 2 of the thesis trajectory:
reproduce → audit → improve). Every finding is classified as either a
**fidelity bug** (the code doesn't implement what the paper describes) or a
**structural weakness** (a limitation of the published method itself, raw
material for the thesis's own contribution in phase 3).

## Read this first

**[`GatewayNAS_Algorithms1-3_Audit_Note.docx`](./GatewayNAS_Algorithms1-3_Audit_Note.docx)**
— the full audit note: methodology, 12 findings across the three algorithms,
a consolidated classification table, and next steps.

## Headline findings

- **Algorithm 3**: the code's single running-max comparison is *mathematically
  equivalent* to the paper's two-level c*/confirm structure (0% mismatch,
  n=3,000) — an initial "more greedy" hypothesis was tested and retracted.
  The one confirmed divergence: the inner loop evaluates c=0 at every k,
  which the literal pseudocode never does beyond the initial starting point.
- **Algorithm 1**: ξ_MEM (required in the paper) is entirely absent from the
  code — confirmed by a direct grep. Memory protection is instead reactive
  (a killed subprocess falls back to `params = 0`), tested by simulating an
  OOM-style `SIGKILL` against the real `evaluate_params_of_architecture`
  method.
- **Algorithm 2**: the code returns exactly one fewer architecture than the
  paper's literal pseudocode — a deterministic off-by-one, confirmed both by
  an independent re-implementation (5,000 trials) and by direct execution of
  the real, unmodified method (500 trials). A related edge case causes an
  unhandled `IndexError` when the budget remaining for Algorithm 2 is zero
  or negative at the start.

## Reproducing the results

Every script below is self-contained: `scripts/GatewayNAS.py` is the
official, unmodified source (cloned from the authors' repo), and every test
script resolves it via a path relative to its own location — no external
clone or network access needed.

```bash
cd scripts/
python3 compare_algo3.py                  # 2,000 trials — Algorithm 3, basic comparison
python3 compare_algo3_factorial.py        # 3,000 trials — Algorithm 3, factorial isolation
python3 compare_algo2_5000trials.py       # 5,000 trials — Algorithm 2, off-by-one (seed=42)
python3 test_real_offbyone.py             # 500 trials — Algorithm 2, real method (seed=42)
python3 test_real_crash.py                # boundary cases — Algorithm 2 crash condition
python3 test_xi_mem_mechanism.py          # real-method memory fallback test
```

All six were re-verified from a clean, isolated copy of this exact folder
immediately before this audit note was finalized.

## Status

Ready for supervisor (Deepak) review. Open next steps are listed at the end
of the audit note — priority: patch the Algorithm 2 crash bug (Finding C.2),
then decide on phase-3 direction using Findings A.1/A.2 (evaluation noise,
seed control) as candidate levers.
