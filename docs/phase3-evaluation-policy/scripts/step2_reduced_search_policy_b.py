"""
Step 2 -- Reduced-scale integration check for the Policy B patch.

Verifies, on a small but REAL search (same RAM/Flash/MACC/dataset constraints
as the real VWW search, only time_budget/energy_budget shrunk so Algorithm 2's
existing cropping mechanism keeps the candidate count small), the checklist
items agreed for this step:
  1. search_process calls the patched evaluate_architecture_process correctly
  2. multiple candidates are actually evaluated
  3. Policy B performs three independent 1-epoch trainings per candidate
  4. the mean is computed correctly
  6. the best candidate is returned in the expected format (resulting_architecture.json)
  7. the algorithm stops correctly once the small space is exhausted (or, if
     the timeout is hit first, that this is reported as resource depletion,
     not a silent failure)
Item 5 (invalid-architecture rejection) is Algorithm 1's responsibility, not
Algorithm 3's -- already covered by the separate audit, out of scope here.

THIS IS AN INTEGRATION CHECK, NOT PROOF OF NATURAL TERMINATION. The absence
of the "Process Terminated. Cause: resource depletion." message is consistent
with natural exhaustion, but is not proof by itself -- it could also reflect
an uncaptured print, a message wording change, or a premature stop for an
unrelated reason. This script cross-checks four independent signals instead
of relying on that message alone: (a) how many candidates Algorithm 2 kept in
S_alpha (from the wrapped, unmodified limit_search_space_according_gateway_
resources), (b) how many candidates were actually evaluated (count of unique
[POLICY_B_LOG] call tags in the captured log), (c) whether the termination
message appeared, and (d) resulting_architecture.json's presence, content,
and modification time relative to the run's start/end.

WHY A SMALL time_budget/energy_budget, NOT small RAM/Flash/MACC: RAM/Flash/
MACC define which architectures are admissible at all (Algorithm 1's job) --
shrinking them would test a distorted, unrepresentative search space. The
time/energy budget instead controls how much of that real space Algorithm 2
keeps (its existing, legitimate cropping mechanism) -- the lever the official
system already provides for this purpose.

HOW MANY CANDIDATES TO EXPECT: NOT GUARANTEED. This is a rough estimate, not
a target. Algorithm 1's construction (build_search_space) evaluates
feasibility on a small synthetic batch per candidate, so it is expected to be
fast, but the exact cost is untested here and could consume a meaningful
share of the budget. The t_bar measurement (one real epoch on the full
dataset, for the largest-params architecture) was observed up to ~190s in
the N=10 Phase-3 measurement. Each Policy-B candidate's three independent
1-epoch trainings were observed at ~60-200s per epoch there, i.e. roughly
180-600s per candidate. Under those observed numbers a 40-minute budget could
plausibly leave room for anywhere from 0 to several candidates -- treat the
actual count from this run's log as the real answer, not the estimate above.

Uses the exact same real, verified parameters as run_real_experiment.py
(Phase-3 measurement) and search_stratified.py (the original full search),
except time_budget/energy_budget, which are deliberately small here.
"""
import sys, os, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from GatewayNAS import GatewayNAS
from patch_policy_b_evaluation import apply_policy_b_patch

# --- Real, verified VWW search constraints (identical to search_stratified.py) ---
ram_upper_bound = 40960
flash_upper_bound = 131072
MACC_upper_bound = 2740000
peak_power_consumption = 2.8
val_split = 0.3
cache = False
input_shape = (50, 50, 3)
path_to_training_set = '/home/youss/workspace/GatewayNAS/archive/vww_datasets_reconstructed/visual_wake_words_full/maxi_train'

# --- Deliberately small budget for this integration check ONLY. See the
# "HOW MANY CANDIDATES TO EXPECT" note in the module docstring: this is an
# estimate range, not a guarantee. ---
time_budget = 40 * 60          # 2400 s
energy_budget = time_budget * peak_power_consumption

run_dir = os.getcwd()
print(f"=== Step 2: reduced-scale Policy B integration check ===")
print(f"Working directory (resulting_architecture.json will be written here,")
print(f"relative to wherever this script is LAUNCHED from, not where the .py file lives): {run_dir}")
print(f"time_budget={time_budget}s ({time_budget/60:.0f} min), energy_budget={energy_budget}Ws")
run_start = datetime.datetime.now()
print(f"Started at {run_start.isoformat()}\n")

if not os.path.isdir(path_to_training_set):
    print(f"ERROR: path_to_training_set does not exist on this machine: {path_to_training_set}")
    print("Update the path at the top of this script before running (see the note in the")
    print("Phase-3 measurement about the original search_stratified.py path having gone stale).")
    sys.exit(1)

resulting_json_path = os.path.join(run_dir, "resulting_architecture.json")
if os.path.isfile(resulting_json_path):
    print(f"NOTE: a pre-existing resulting_architecture.json was found at {resulting_json_path}")
    print("and will be overwritten by this run (this is also official search() behaviour).\n")

nas = GatewayNAS(
    ram_upper_bound, flash_upper_bound, MACC_upper_bound,
    peak_power_consumption, energy_budget, time_budget,
    path_to_images=path_to_training_set,
    val_split=val_split, cache=cache, input_shape=input_shape,
)

apply_policy_b_patch(nas)
nas.policy_b_verbose = True   # opt-in diagnostic prints for this check only

# search() is the official public entry point: it forks search_process into a
# child process, enforces the same time_budget/energy_budget as an outer safety
# timeout, and writes/reports resulting_architecture.json -- unmodified from the
# official code; we call it exactly as search_stratified.py does.
nas.search()

run_end = datetime.datetime.now()
print(f"\nFinished at {run_end.isoformat()} (elapsed: {(run_end - run_start).total_seconds():.1f}s)")

print("\n=== Post-run cross-check (run this against the captured log, e.g. step2_log.txt) ===")
print("(a) Candidates Algorithm 2 kept in S_alpha:")
print("    grep 'Algorithm 2 kept' step2_log.txt")
print("(b) Candidates actually evaluated (count of DISTINCT call tags, robust to (k,c) repeats):")
print("    grep -oE '\\[POLICY_B_LOG\\]\\[[a-f0-9]+\\]' step2_log.txt | sort -u | wc -l")
print("(c) Each evaluated candidate should show exactly 3 per-run lines plus 1 MEAN line under its own tag:")
print("    grep -oE '\\[POLICY_B_LOG\\]\\[[a-f0-9]+\\]' step2_log.txt | sort | uniq -c   # expect every tag exactly 4 times")
print("(d) Was the outer timeout hit, or did the small space exhaust naturally?")
print("    grep 'Process Terminated' step2_log.txt   # if this prints something, the timeout was hit first")
print("Draw a conclusion only from (a)-(d) TOGETHER: e.g. if (b)'s count equals (a)'s kept-count AND (d) is empty")
print("AND resulting_architecture.json's mtime is comfortably before this run's end time, natural exhaustion is")
print("well-supported. Any mismatch (fewer evaluated than kept, or (d) non-empty) means the timeout was likely")
print("hit first -- still a valid, correctly-handled integration check, just not proof of natural exhaustion.")

print(f"\n=== resulting_architecture.json ===")
if os.path.isfile(resulting_json_path):
    mtime = datetime.datetime.fromtimestamp(os.path.getmtime(resulting_json_path))
    with open(resulting_json_path) as fp:
        contents = fp.read()
    print(f"Path: {resulting_json_path}")
    print(f"Last modified: {mtime.isoformat()} (run started {run_start.isoformat()}, ended {run_end.isoformat()})")
    print(f"Contents: {contents}")
else:
    print(f"WARNING: {resulting_json_path} was not created -- investigate before proceeding to Step 3.")
    print("(Note: the official code writes it as a bare relative path, i.e. into whatever directory")
    print(f" this script was launched from -- confirmed here as {run_dir} -- not necessarily the script's own folder.)")
