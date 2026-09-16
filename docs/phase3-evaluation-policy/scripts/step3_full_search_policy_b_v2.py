"""
Step 3 v2 -- Full-scale Policy B search on VWW, against the CORRECTED
stratified GatewayNAS.py (manifest-based nas/final split), with a budget
re-derived from real measurements taken under this corrected pipeline.

WHY v2: the first Step 3 run (budget: 13h, derived from a Step 2 run against
the WRONG, non-stratified GatewayNAS.py) produced (k=8,c=5) using the full
115k-image dataset for search evaluation instead of the paper's intended 10%
NAS subset (nas_10pct, ~11.5k images) -- discovered only when preparing Step 4
and diffing against the real file that produced the (k=7,c=2)/76.14% baseline.
That earlier (k=1,c=0) and (k=8,c=5) result are NOT valid for any comparison
and must not be reported as such. This script re-runs Step 3 correctly.

REPRODUCTION PROTOCOL (unchanged from v1): Algorithm 2 is unmodified here
(only wrapped for logging), so this run should reproduce the baseline's exact
coverage. Whatever count Algorithm 2 keeps here is compared, after the run,
to what Algorithm 2 kept in the CORRECTED Step 2 run (25/61 candidates, per
the stratified nas_10pct-based Sα) -- not to the old, wrong-pipeline numbers.

BUDGET DERIVATION (real numbers from the corrected Step 2 run, not a guess):
  - Fixed cost of Algorithm 1 (build_search_space, stm32tflm feasibility
    checks) + t_bar measurement (one real epoch on the NAS 10% subset, for
    the largest-params architecture): total energy budget (6720 Ws) minus
    what remained after this step (4686.05 Ws) = 2033.95 Ws -> at 2.8 W =
    726.4 s (~12.1 min). Roughly half the 1399 s measured under the WRONG
    (full-dataset) pipeline, consistent with t_bar now also training on the
    smaller ~11.5k-image NAS subset instead of the full 115k-image dataset.
  - Worst observed per-epoch time under the corrected pipeline (Step 2,
    N=2, 25 kept / 24 evaluated candidates): 24 s -- versus 223 s under the
    wrong pipeline, consistent with the ~10x smaller NAS-subset epoch size
    (505 batches/epoch here vs. 5042 under the full dataset).
  - Policy B: 3 independent epochs/candidate = 3 x 24 s = 72 s/candidate
    (empirical worst observed, not a formal upper bound).
  - Budget = fixed_cost + 61 x per_candidate = 726 + 61 x 72 = 726 + 4392
           = 5118 s (~1h25).
  - This script uses 3 hours (10800 s) -- a generous safety margin above
    that bound, since Step 2's N=2 sample may not have hit the true worst
    case, and because the corrected Sα's size (61 candidates before
    cropping, same Shat as before -- only the per-candidate evaluation
    pipeline changed) is unaffected by the pipeline fix.

Uses the exact same real, verified search constraints as before -- RAM/
Flash/MACC unchanged. path_to_images is no longer used directly for search
(the stratified GatewayNAS.py reads from manifests instead), but is still
passed to the constructor since other code paths (e.g. determining
input_shape/num_classes) may rely on path_to_images being non-None.
"""
import sys, os, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from GatewayNAS import GatewayNAS
from patch_policy_b_evaluation import apply_policy_b_patch

# --- Real, verified VWW search constraints (unchanged) ---
ram_upper_bound = 40960
flash_upper_bound = 131072
MACC_upper_bound = 2740000
peak_power_consumption = 2.8
val_split = 0.3
cache = False
input_shape = (50, 50, 3)
path_to_training_set = '/home/youss/workspace/GatewayNAS/archive/vww_datasets_reconstructed/visual_wake_words_full/maxi_train'

# --- Budget derived from real measurements under the CORRECTED pipeline (see docstring) ---
time_budget = 3 * 60 * 60      # 10800 s
energy_budget = time_budget * peak_power_consumption

run_dir = os.getcwd()
print(f"=== Step 3 v2: full-scale Policy B search (CORRECTED stratified pipeline) ===")
print(f"Working directory: {run_dir}")
print(f"time_budget={time_budget}s ({time_budget/3600:.1f}h), energy_budget={energy_budget}Ws")
print(f"Budget derivation: fixed_cost(726s, measured under corrected pipeline) + 61 x")
print(f"worst_observed_per_candidate(72s, from 24s/epoch x 3 independent epochs, empirical,")
print(f"not a formal upper bound) = ~5118s (~1h25), + generous safety margin -> 3h.")
print(f"REPRODUCTION PROTOCOL: Algorithm 2 is unmodified (only wrapped for logging). The")
print(f"corrected Step 2 run (N=2) kept 25/61 candidates under this pipeline -- compare this")
print(f"run's kept-count to that, NOT to the earlier wrong-pipeline run's numbers.")
run_start = datetime.datetime.now()
print(f"Started at {run_start.isoformat()}\n")

if not os.path.isdir(path_to_training_set):
    print(f"ERROR: path_to_training_set does not exist on this machine: {path_to_training_set}")
    sys.exit(1)

resulting_json_path = os.path.join(run_dir, "resulting_architecture.json")
if os.path.isfile(resulting_json_path):
    print(f"NOTE: a pre-existing resulting_architecture.json was found at {resulting_json_path}")
    print("and will be overwritten (official search() behaviour). Back it up first if needed --")
    print("e.g. the invalid (k=8,c=5) result from the wrong-pipeline Step 3 run.\n")

nas = GatewayNAS(
    ram_upper_bound, flash_upper_bound, MACC_upper_bound,
    peak_power_consumption, energy_budget, time_budget,
    path_to_images=path_to_training_set,
    val_split=val_split, cache=cache, input_shape=input_shape,
)

apply_policy_b_patch(nas)
nas.policy_b_verbose = True

nas.search()

run_end = datetime.datetime.now()
print(f"\nFinished at {run_end.isoformat()} (elapsed: {(run_end - run_start).total_seconds():.1f}s, "
      f"{(run_end - run_start).total_seconds()/3600:.2f}h)")

print("\n=== Post-run cross-check ===")
print("(a) Candidates Algorithm 2 kept in S_alpha (compare to corrected Step 2's 25/61, NOT the")
print("    old wrong-pipeline run's count):")
print("    grep 'Algorithm 2 kept' step3_v2_log.txt")
print("(b) Candidates actually evaluated by Policy B (distinct call tags):")
print("    grep -oE '\\[POLICY_B_LOG\\]\\[[a-f0-9]+\\]' step3_v2_log.txt | sort -u | wc -l")
print("(c) Each candidate should show exactly 3 per-run lines + 1 MEAN line:")
print("    grep -oE '\\[POLICY_B_LOG\\]\\[[a-f0-9]+\\]' step3_v2_log.txt | sort | uniq -c")
print("(d) Was the 3h timeout hit, or did the search exhaust S_alpha naturally? IMPORTANT: use")
print("    this exact string, NOT 'Process Terminated' alone -- that phrase also appears in")
print("    this script's own printed instructions, causing a false-positive self-match if you")
print("    grep the whole log for it:")
print("    grep 'Cause: resource depletion' step3_v2_log.txt")
print("(e) Confirm the corrected pipeline was used throughout (should appear many times):")
print("    grep -c 'NAS STRATIFIED DATASET' step3_v2_log.txt")
print("    grep -c 'using split=nas' step3_v2_log.txt")

print(f"\n=== resulting_architecture.json ===")
if os.path.isfile(resulting_json_path):
    mtime = datetime.datetime.fromtimestamp(os.path.getmtime(resulting_json_path))
    with open(resulting_json_path) as fp:
        contents = fp.read()
    print(f"Path: {resulting_json_path}")
    print(f"Last modified: {mtime.isoformat()}")
    print(f"Contents: {contents}")
    print(f"\nCompare against baseline Policy A result: (k=7, c=2), 76.14% dataset accuracy.")
    print(f"(Note: this comparison still requires Step 4 -- full 100-epoch training + test set")
    print(f"evaluation of whatever architecture this run confirms -- before it is meaningful.)")
else:
    print(f"WARNING: {resulting_json_path} was not created -- investigate before proceeding.")
