# GatewayNAS — Algorithms 1-3 Audit Note

*Official code (`GatewayNAS.py`) versus the published pseudocode of Algorithms 1, 2, and 3*

Youssouf Keita — M.Tech Thesis, VLSI Design and Embedded Systems, KIIT University — Supervisor: Dr. Deepak Rout

## 1. Purpose and Scope

This note documents a line-by-line audit of the search-space generation, cropping, and search strategy implemented in the official GatewayNAS repository (AndreaMattiaGaravagno/GatewayNAS, file `GatewayNAS.py`), compared against Algorithms 1, 2, and 3 as published in Garavagno et al., "Searching Neural Architectures for Sensor Nodes on IoT Gateways," IEEE Internet of Things Journal, vol. 12, no. 21, 2025. Part A covers Algorithm 3 (search strategy, method `search_process`), Part B covers Algorithm 1 (search-space creation, method `build_search_space`), and Part C covers Algorithm 2 (search-space cropping, method `limit_search_space_according_gateway_resources`).

This is a reproduction-fidelity audit (phase 2 of the thesis trajectory: reproduce → audit → improve). Any divergence found here is classified as either (a) a **fidelity bug** — the code does not implement what the paper describes, to be corrected and documented separately from the paper's baseline behaviour — or (b) a **structural weakness** of the published method itself, which is raw material for the thesis's own contribution (phase 3) rather than a bug to fix.

## Verification Note

Every empirical claim in this note was re-executed and its output captured to a log file immediately before this note was finalized, rather than relying on results from earlier in the audit process. Where a claim concerns the behaviour of the official code itself (Findings B.1, C.1, C.2), the actual unmodified `GatewayNAS` class was imported and its real methods were called directly — not a hand-written re-transcription of their logic — with only the inner, TensorFlow-dependent training calls monkey-patched to controlled stand-ins; the outer methods under test (`evaluate_params_of_architecture`, `limit_search_space_according_gateway_resources`) ran exactly as written in the source.

This bundle is self-contained and was verified to reproduce every result above from a clean, isolated directory: `GatewayNAS.py` (the official, unmodified file, as cloned from AndreaMattiaGaravagno/GatewayNAS) is included alongside every test script, and every script resolves it via a path relative to its own location rather than any machine-specific path. No external clone or network access is required to reproduce the results in Parts B and C.

One methodological caveat applies to the Part A trial scripts (`compare_algo3.py` and its variants): the search-space shape parameters were drawn from Python's global `random` module without an explicit top-level seed, so the exact trial counts and percentages differ slightly between separate runs (for example 305 vs. 332 mismatches out of 2,000 trials for the same script). The qualitative conclusions were unaffected by this, and the single decisive 0%-mismatch result (Section A.3.1) was independently reproduced twice with zero mismatches both times. Parts B and C, by contrast, use a single fixed seed (42) throughout and reproduce their exact figures on every run, including from this bundle.

## 2. Methodology

- Read the paper's stated algorithm and textual description (Section IV-B, Algorithm 3) in full.
- Extract the exact corresponding code from the official, unmodified repository (not the reproduction fork's patched version).
- Formulate precise, falsifiable questions about specific mechanisms (evaluation noise, seed control, comparison structure).
- Where a question concerns algorithmic behaviour rather than a single value, build a controlled empirical test: reimplement both the literal pseudocode and the official code's logic as isolated Python functions operating on synthetic (k,c) search spaces and accuracy landscapes, then compare their output over many randomized trials, varying one structural factor at a time.
- Draw no conclusion about a divergence until it is confirmed by this controlled comparison — a structural difference in the source code is not sufficient evidence on its own that the algorithm's output differs.

---

## Part A — Algorithm 3 (Search Strategy)

### A.1 Finding 1 — Evaluation noise and optimistic bias

Function `evaluate_architecture_process` (lines 359-370) trains each candidate architecture for a single run of `self.epochs_to_evaluate` = 3 epochs, with no averaging across seeds or repeated runs:

```python
max_val_acc = 0
for i in range(self.epochs_to_evaluate):
    hist = model.fit(train_ds, epochs=1, validation_data=validation_ds, validation_freq=1)
    if hist.history['val_accuracy'][0] > max_val_acc:
        max_val_acc = hist.history['val_accuracy'][0]
q.put(np.around(max_val_acc, decimals=3))
```

`f(k,c)` is therefore not simply noisy but a stochastic, potentially unstable, and optimistically biased estimator: it retains the single highest validation accuracy observed across 3 epochs of one training run, rather than a converged or averaged performance. An architecture can be confirmed on the strength of a transient peak that is not representative of its stable performance.

### A.2 Finding 2 — Seed control

`grep` across `GatewayNAS.py` for seed/random occurrences returns exactly three matches, all set to `seed=11`:

```
Line 156  load_images_train_and_val()      -- training split
Line 169  load_images_train_and_val()      -- validation split
Line 493  test_tflite_model_process()      -- test split
```

- **Image datasets**: the train/validation split composition is reproducible (`seed=11`), but no global TensorFlow/NumPy/Python seed is set anywhere in the file, so model weight initialization and epoch-level shuffling remain non-deterministic across repeated evaluations of the same (k,c).
- **Time-series datasets**: `load_time_series_train_and_val()` (lines 105-118) calls `.shuffle(1000)` (line 107) and `tf.keras.utils.split_dataset(x, right_size=self.val_split)` (line 109) with no seed at all — this is the same class of stratification/reproducibility bug already confirmed and patched for the CWRU reproduction (Table VIII), now located precisely at these two lines for the general case.
- **GPU non-determinism**: `os.environ['CUDA_VISIBLE_DEVICES'] = '-1'` (line 245) forces CPU only inside `evaluate_params_of_architecture_process` (the Algorithm 1 feasibility check). It is not set inside `evaluate_architecture_process` (line 359, the Algorithm 3 evaluation). If a GPU is available on the gateway during the search, cuDNN-level non-determinism is an additional, currently unmitigated noise source specific to TensorFlow (not PyTorch, which this codebase does not use).

### A.3 Finding 3 — Comparison structure: global running maximum versus local c*

The published pseudocode structures the search as two explicit comparison levels: an inner loop that finds c\*, the best c for a fixed k̄ by comparing only candidates that share that k̄, and an outer confirmation step that compares f(k̄, c\*) against f(k,c) of the last confirmed solution. The official code instead uses a single, persistent variable `max_val_acc`, initialized once before the outer loop and never reset, against which every candidate at every k̄ is compared directly.

An initial reading suggested this made the official code a distinct, more greedy algorithm with a weaker guarantee than the published two-level structure. This was tested directly rather than asserted.

#### A.3.1 Controlled empirical test

Both algorithms were re-implemented literally as isolated Python functions (search space and accuracy landscape as lookup tables, no model training involved) and run head-to-head over 3,000 randomized trials with varying search-space shapes and random accuracy landscapes (`compare_algo3_factorial.py` — distinct from `compare_algo3.py`, which runs the simpler 2,000-trial test in Section A.3 above). Four configurations of the two-level ("paper-style") algorithm were tested against the official code's exact logic, factorially varying two structural parameters: where the inner c-loop starts, and what value the comparison threshold is initialized to.

| Inner loop starts at | Initial comparison threshold | Mismatch vs. official code (3,000 trials) |
|---|---|---|
| c = 0 (matches official code) | -infinity (matches official code) | **0 (0.0%)** |
| c = 0 | f(1,0), actually evaluated | 503 (16.8%) |
| c = 1 (matches literal pseudocode) | -infinity | 936 (31.2%) |
| c = 1 (matches literal pseudocode) | f(1,0), actually evaluated | 858 (28.6%) |

#### A.3.2 Interpretation

The 0% mismatch row is the decisive result: once the inner loop's start point and the threshold initialization are matched to the official code, the single persistent global maximum and the local per-k̄ c\* with separate outer confirmation produce identical output on every one of 3,000 trials. This is not an approximate agreement — it is an exact, provable equivalence for this configuration, because the invariant "the persistent maximum always equals f of the currently confirmed (k,c)" is preserved by construction: `max_val_acc` is updated and the confirmed (k,c) are written to file in the same conditional block, so no divergence between the two can accumulate.

The gamma variable (controlling step-size reduction of k̄) was not included as a separate factor: the published pseudocode's own lines 13-18 never reset gamma to 0 inside the confirmation branch, so "gamma stays 1 once triggered" is identical in the paper and the code by construction, consistent with the paper's textual description that step reduction is irreversible once started.

The initial hypothesis that the official code implements "a more greedy algorithm with a weaker guarantee" than the published pseudocode is therefore not supported and is retracted. The comparison-structure difference is a valid implementation simplification, not an algorithmic divergence.

#### A.3.3 The one confirmed structural divergence

The single factor that does reproduce a divergence on its own is the inner loop's starting point. The published pseudocode's inner loop condition is literally "while (k̄, c̄+1) is in Sα" — it evaluates c = 1, 2, 3, ... and never evaluates c = 0 within this loop for any k̄. The official code's inner loop condition is "while (_k, _c) in self.search_space" with `_c` initialized to 0 — it evaluates c = 0, 1, 2, ... including the base architecture with no building cells stacked, for every k̄ explored by the outer loop, not only for the initial k=1 starting point.

This is a precise, narrow, and empirically confirmed fidelity divergence between the published Algorithm 3 and its official implementation: the code considers one additional candidate architecture per outer-loop iteration (the bare base cell at that k̄) that the literal pseudocode does not describe evaluating beyond the initial starting point.

---

## Part B — Algorithm 1 (Search Space Creation)

Official code: `build_search_space` (lines 276-306), calling `evaluate_params_of_architecture_process` (lines 242-262) for feasibility, and `model` (lines 40-90) for the architecture itself.

### B.1 Finding 4 — Required constraint ξ_MEM is not implemented

Algorithm 1 as published lists four required inputs: ξ_MEM, ξ_RAM, ξ_Flash, ξ_MAC (gateway training memory, edge RAM, edge Flash, edge MAC operations). A full-file search for any mention of memory ("mem", "memory") in `GatewayNAS.py` returns zero matches. The constructor signature (line 14) accepts `max_ram, max_flash, max_macc, peak_power_consumption, energy_budget, time_budget` — there is no `max_mem` parameter and no explicit φ_MEM(A) ≤ ξ_MEM check anywhere. This absence is a direct grep result, not an inference.

Gateway memory exhaustion is instead handled reactively rather than proactively: `evaluate_params_of_architecture` (the wrapper around `evaluate_params_of_architecture_process`, lines 264-274) runs each candidate's training attempt in a separate OS process; if that process is killed before it calls `q.put(...)`, its result queue is left empty, and the wrapper falls back to `params = 0`, which the feasibility test treats as infeasible. This was tested by calling the actual, unmodified `evaluate_params_of_architecture` method directly on an imported `GatewayNAS` instance — not a re-transcription of its logic — with only the inner, TensorFlow-heavy `evaluate_params_of_architecture_process` monkey-patched to terminate itself with `os._exit(137)` (the exit code an OS out-of-memory killer produces via SIGKILL) instead of training. The outer wrapper's own Process/Queue creation and empty-queue fallback ran exactly as written in the source. The call returned `params = 0`, correctly treated as infeasible.

What remains unverified — and is not claimed as confirmed — is whether a genuine TensorFlow out-of-memory condition on real embedded hardware actually terminates the subprocess the same way a simulated SIGKILL does, rather than raising a catchable `ResourceExhaustedError` that TensorFlow itself might handle differently. This would require testing on the actual constrained gateway hardware, not a controlled substitute, and is left as an open item distinct from the confirmed fallback logic above.

### B.2 Finding 5 — An unstated feasibility criterion

`model()` (lines 62-79) adds a feasibility condition not listed among the paper's stated constraints: if the spatial resolution of the feature map would shrink to 1 pixel/timestep or below before a building cell's max-pooling operation, the candidate is marked `number_of_cells_limited = True` (lines 63-70) and is treated as infeasible in `evaluate_params_of_architecture_process` (line 253), regardless of RAM/Flash/MAC. This is a sound practical safeguard (pooling cannot continue below 1×1), but it extends feasibility beyond eq. (2) of the paper without being disclosed as a fifth constraint.

### B.3 Open item — monotonicity assumption (not tested here)

Algorithm 1's early-stopping structure (inner while loop stops at the first infeasible c; outer loop stops at the first k with (k,0) infeasible) implicitly assumes feasibility is monotonic in c for a fixed k, and monotonic in k at c=0. This was not verified against real RAM/Flash/MACC measurements in this pass — doing so would require re-examining the per-(k,c) feasibility logs already produced by `build_search_space` during past runs, rather than a synthetic test, and is left as an open item.

---

## Part C — Algorithm 2 (Search Space Cropping)

Official code: `limit_search_space_according_gateway_resources` (lines 325-357).

### C.1 Finding 6 — Systematic off-by-one undercount

The published pseudocode fills Sα with an incremental per-item check: it accepts the next candidate if the count already in Sα, multiplied by t̄, does not exceed ξ_Time (and likewise for energy) — checked with the count taken *before* the candidate is added, so the very first candidate is always accepted for free (0 × t̄ ≤ ξ_Time for any non-negative budget). The official code instead estimates a total count N by widening a counter until N × the full per-architecture cost first reaches or exceeds the budget, then subtracts 1 (line 348), and removes the excess from the end of the already-built search space (lines 353-355).

This was verified two ways, each with its own single fixed random seed for exact reproducibility. First, an independent re-implementation of both mechanisms as isolated Python functions (`compare_algo2_5000trials.py`, seed=42) was compared over 5,000 randomized (search-space size, cost, budget) trials: the official-code logic returned exactly one fewer architecture than the literal pseudocode in 5,000 out of 5,000 trials (100%). Second, and more directly, the actual unmodified `limit_search_space_according_gateway_resources` method was imported and executed (`test_real_offbyone.py`, seed=42, with only the TensorFlow training calls stubbed out) against 500 further randomized configurations, comparing its real output directly to the paper's formula computed independently for the same inputs: the same exact +1 difference was observed in 500 out of 500 trials, with zero exceptions in either test.

| Verification method | Trials | Result |
|---|---|---|
| Independent re-implementation of both mechanisms | 5,000 | +1 in 100% of trials |
| Actual unmodified method, executed directly | 500 | +1 in 100% of trials |

### C.2 Finding 7 — Unhandled crash, precisely when the pre-cropping budget is exhausted

The off-by-one in Finding 6 has a critical boundary case, but it is narrower than first thought and was corrected after direct testing. If `number_of_architectures_to_evaluate` never gets past its initial value of 0 — which line 348 then unconditionally decrements to -1, with no lower-bound guard — lines 353-355 attempt one more list `.pop()` than there are elements, raising an unhandled `IndexError: pop from empty list`.

An initial claim that this triggers whenever the budget is merely "too small for one architecture" was tested directly against the real, unmodified method and found to be incorrect: because the while loop's condition (line 341) compares against a running cost that starts at exactly 0, the loop body always executes at least once whenever the remaining budget is any positive number, however small — so a budget far below the cost of one architecture still returns gracefully with an empty search space, not a crash.

| Test case (executed against the real method) | Outcome |
|---|---|
| Comfortable budget | No crash — 11 architectures kept |
| Budget far below the cost of 1 architecture, but positive (5 vs. 90) | No crash — empty search space, 0 architectures |
| Tiny but strictly positive budget (0.001) | No crash — empty search space, 0 architectures |
| Extremely tiny positive budget (1e-9), consumed by real elapsed time before the check | **CRASH** — `IndexError: pop from empty list` |
| Budget passed as exactly 0.0 | **CRASH** — `IndexError: pop from empty list` |

Code analysis and the boundary tests above together indicate that the crash appears specifically when the budget remaining for Algorithm 2 — after subtracting the real wall-clock time and energy already spent by Algorithm 1's search-space construction and t̄ measurement — is zero or negative at the moment `limit_search_space_according_gateway_resources` begins, not merely smaller than one architecture's cost. Strictly positive budgets, even far below the cost of one architecture, were confirmed by direct testing (0.001, and 5-vs-90) to return an empty search space normally, without crashing. This condition follows from tracing the while loop's logic (line 341: the running cost starts at exactly 0, so the loop body executes at least once whenever the remaining budget is any positive number) and is corroborated at the two boundary points actually tested (0 and 1e-9); it has not been verified across the full continuum of possible real-valued budgets, so it is best read as the code's evident behaviour rather than an exhaustively proven if-and-only-if. In the paper's own experiments (Table VI), the tightest tested budget (one third of the maximum) still left comfortable room after Algorithm 1's cost, so this boundary was never hit in the reported runs. It remains a real, reproducible risk specifically for configurations where Algorithm 1's own construction time approaches or exceeds the total configured `time_budget` or `energy_budget` — for instance a very large search space combined with an aggressive overall budget.


### C.2 — Fix Applied and Verified

A minimal, one-line patch was applied to a working copy of `GatewayNAS.py` (the bundled official file itself is left unmodified, per the baseline-versus-contribution separation for this thesis). Line 348 changes from:

```python
number_of_architectures_to_evaluate -= 1
```

to:

```python
number_of_architectures_to_evaluate = max(0, number_of_architectures_to_evaluate - 1)
```

This is provably a no-op everywhere except the crash case: the while loop only ever leaves the counter at 0 pre-decrement when its body never executes even once — exactly the trigger condition identified above (budget already ≤ 0 at the first check). In every other case the counter is ≥ 1 pre-decrement, hence ≥ 0 post-decrement, and `max(0, x) = x` for any x ≥ 0. The `pop()` loop itself (lines 353-355) is untouched.

Verified by replaying the same 5 boundary cases from the table above against both the unpatched and the patched file, executing the real, unmodified `limit_search_space_according_gateway_resources` method in each case (`test_c2_fix_regression.py`, bundled with this note, re-verified from a clean directory immediately before this update):

| Case | Before | After | Verdict |
|---|---|---|---|
| Comfortable budget | `no_crash: 11` | `no_crash: 11` | Unchanged |
| 5 vs 90 (positive, below cost) | `no_crash: 0` | `no_crash: 0` | Unchanged |
| Tiny but strictly positive (0.001) | `no_crash: 0` | `no_crash: 0` | Unchanged |
| Zero budget (0.0) | `CRASH: IndexError` | `no_crash: 0` | Fixed |
| Extremely tiny (1e-9) | `CRASH: IndexError` | `no_crash: 0` | Fixed |

All three previously-non-crashing cases are byte-identical before and after; both previously-crashing cases now return gracefully with an empty search space (0 architectures kept) — the correct semantics, since a zero or negative budget genuinely admits zero architectures, not an error. **Finding C.2 is considered closed by this fix.**

### C.3 Finding 8 — A positive refinement beyond the published pseudocode

Lines 336-339 subtract the wall-clock time already spent by Algorithm 1 (building the full search space and measuring the largest architecture's per-epoch time) from the energy and time budgets before Algorithm 2 computes how many architectures fit. The published pseudocode does not describe this accounting — it treats ξ_Time and ξ_Energy as available in full for the cropping step alone. The code's behaviour is more realistic and more conservative than the literal pseudocode, and is worth preserving as-is in any future modification.

---

## Consolidated Classification Summary (Algorithms 1-3)

| # | Finding | Observation on official code | Classification |
|---|---|---|---|
| A.1 | Evaluation noise | Single training run per candidate, 3 epochs, max-over-epochs (optimistic bias); no averaging | Structural weakness (phase-3 lever) |
| A.2a | Seed — images | Split composition reproducible (seed=11); model weights and epoch shuffling not seeded | Structural weakness |
| A.2b | Seed — time series | No seed anywhere in shuffle/split (lines 107, 109) | Fidelity bug — same root cause already patched for CWRU |
| A.2c | Seed — GPU | CUDA not forced off during Algorithm 3 evaluation (only during Algorithm 1 feasibility check) | Structural weakness (TF/cuDNN, not PyTorch) |
| A.3 | Comparison structure (global vs. local) | Provably equivalent to the two-level pseudocode once loop bounds/threshold match (0% mismatch, n=3,000) | Not a divergence — hypothesis retracted |
| A.3b | Inner loop start point | Code evaluates c=0 at every k̄; pseudocode's inner loop only ever evaluates c ≥ 1 | Fidelity bug — confirmed, narrow |
| B.1 | ξ_MEM not implemented | No memory parameter/check (confirmed by grep); reactive fallback tested and works for a simulated crash; real-hardware OOM behavior untested | Fidelity gap + structural weakness |
| B.2 | Unstated feasibility criterion | Spatial-collapse guard (`number_of_cells_limited`) not listed among the paper's four constraints | Underspecification (minor) |
| B.3 | Monotonicity assumption | Early-stopping structure assumes monotonic feasibility in c and k — untested in this pass | Open item |
| C.1 | Off-by-one undercount | Code returns exactly one fewer architecture than the literal pseudocode; confirmed both by re-implementation (5,000 trials) and direct execution of the real method (500 trials) | Fidelity bug — confirmed, systematic |
| C.2 | Crash when pre-cropping budget ≤ 0 | Crash confirmed on the real method only when budget remaining after Algorithm 1's own cost is zero/negative, not merely small | Fidelity/robustness bug — **FIXED** (see C.2 fix above), verified on the same 5 cases |
| C.3 | Elapsed-time accounting | Code subtracts Algorithm 1's own time/energy cost from the budget before cropping; pseudocode does not | Positive refinement beyond the paper |

## Next Steps

- Decide, with Deepak, whether the c=0-at-every-k̄ divergence (A.3b) changes the resulting architecture in the actual VWW/CIFAR/Melanoma/CWRU runs already completed.
- Finding C.2 (the crash bug) has been patched and re-tested (see C.2 fix above) — closed.
- Decide whether to correct the off-by-one (C.1) in the reproduction fork, and document it as a deliberate deviation from the official code if so, per the baseline-versus-contribution separation established for this thesis.
- Carry forward Findings A.1 (evaluation noise) and A.2 (seed control) as candidate levers for the thesis's own contribution: a more reliable f(k,c) estimator could change which architectures Algorithm 3 confirms, without touching the deployed model's RAM/Flash/MACC/latency.
- Resolve the open item B.3 (monotonicity) using the per-(k,c) feasibility logs already produced by past `build_search_space` runs, rather than a new synthetic test.
- All code and comparison scripts used to produce the results in this note are bundled with it and retained for reproducibility: `compare_algo3.py`, `compare_algo3_factorial.py` (Part A); `GatewayNAS.py`, the official unmodified source, plus `test_xi_mem_mechanism.py` (Part B); `compare_algo2_5000trials.py`, `test_real_offbyone.py`, `test_real_crash.py`, `test_c2_fix_regression.py` (Part C).
