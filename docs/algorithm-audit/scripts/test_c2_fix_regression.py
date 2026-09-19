"""
Regression test for the Finding C.2 fix: replays the exact 5 boundary cases
from test_real_crash.py against BOTH the unpatched and the patched
GatewayNAS.py, executing the ACTUAL limit_search_space_according_gateway_
resources method in each case (not a re-transcription) -- only
build_search_space and evaluate_time_per_epoch_of_architecture_with_most_params
are monkey-patched to controlled instant stand-ins, exactly as in
test_real_crash.py.

THE FIX (one line, GatewayNAS.py, was line 348):
    number_of_architectures_to_evaluate -= 1
becomes:
    number_of_architectures_to_evaluate = max(0, number_of_architectures_to_evaluate - 1)

WHY THIS IS PROVABLY A NO-OP EXCEPT IN THE CRASH CASE: the while loop (lines
341-346) only ever leaves number_of_architectures_to_evaluate at 0 pre-decrement
when its body never executes even once -- i.e. exactly the crash-triggering
condition (updated_energy_budget or updated_time_budget <= 0 at the start,
per Finding C.2's refined trigger). In every other case the loop body runs at
least once, so number_of_architectures_to_evaluate >= 1 pre-decrement, hence
>= 0 post-decrement -- and max(0, x) = x for any x >= 0. The fix therefore
cannot change behaviour anywhere except the single case it targets; this
script confirms that empirically across all 5 previously-tested cases.
"""
import sys, os, datetime, types, importlib
import numpy as np

def run_case(gateway_nas_module, search_space_size, per_arch_time, per_arch_energy_per_time,
             time_budget, energy_budget, label):
    GatewayNAS = gateway_nas_module.GatewayNAS
    dummy_x = np.zeros((4, 8, 8, 3))
    dummy_y = np.zeros((4, 2))
    nas = GatewayNAS(max_ram=1, max_flash=1, max_macc=1,
                      peak_power_consumption=per_arch_energy_per_time,
                      energy_budget=energy_budget, time_budget=time_budget,
                      x=dummy_x, y=dummy_y, path_to_images=None)
    nas.epochs_to_evaluate = 3
    nas.start_time = datetime.datetime.now()

    nas.search_space = [(k, 0) for k in range(1, search_space_size + 1)]
    nas.build_search_space = lambda: None
    nas.architecture_with_max_params = (search_space_size, 0)
    nas.evaluate_time_per_epoch_of_architecture_with_most_params = lambda: per_arch_time / nas.epochs_to_evaluate

    try:
        nas.limit_search_space_according_gateway_resources()
        return ("no_crash", len(nas.search_space))
    except Exception as e:
        return ("crashed", f"{type(e).__name__}: {e}")

CASES = [
    dict(search_space_size=50, per_arch_time=30.0, per_arch_energy_per_time=3.0,
         time_budget=1000.0, energy_budget=1000.0, label="Comfortable budget"),
    dict(search_space_size=50, per_arch_time=30.0, per_arch_energy_per_time=3.0,
         time_budget=5.0, energy_budget=5.0, label="Budget below cost of 1 architecture (5 vs 90)"),
    dict(search_space_size=50, per_arch_time=30.0, per_arch_energy_per_time=3.0,
         time_budget=0.0, energy_budget=0.0, label="Zero budget"),
    dict(search_space_size=50, per_arch_time=30.0, per_arch_energy_per_time=3.0,
         time_budget=0.001, energy_budget=0.001, label="Tiny but strictly positive budget (0.001)"),
    dict(search_space_size=50, per_arch_time=30.0, per_arch_energy_per_time=3.0,
         time_budget=1e-9, energy_budget=1e-9, label="Extremely tiny positive budget (1e-9)"),
]

def load_gatewaynas_from(path):
    sys.path.insert(0, path)
    for mod_name in ["tensorflow_model_optimization.python.core.keras.compat",
                      "tensorflow_model_optimization", "tensorflow", "GatewayNAS"]:
        sys.modules.pop(mod_name, None)
    for mod_name in ["tensorflow_model_optimization.python.core.keras.compat",
                      "tensorflow_model_optimization", "tensorflow"]:
        sys.modules[mod_name] = types.ModuleType(mod_name)
    sys.modules["tensorflow_model_optimization.python.core.keras.compat"].keras = types.ModuleType("keras")
    sys.modules["tensorflow"].data = types.ModuleType("data")
    mod = importlib.import_module("GatewayNAS")
    sys.path.remove(path)
    return mod

UNPATCHED_DIR = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/audit"
PATCHED_DIR = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/c2_fix"

unpatched_mod = load_gatewaynas_from(UNPATCHED_DIR)
patched_mod = load_gatewaynas_from(PATCHED_DIR)

print(f"{'Case':45s} {'BEFORE (unpatched)':25s} {'AFTER (patched)':25s} {'Verdict'}")
print("-" * 115)
all_ok = True
for case in CASES:
    label = case["label"]
    before = run_case(unpatched_mod, **case)
    after = run_case(patched_mod, **case)

    before_str = f"{before[0]}: {before[1]}"
    after_str = f"{after[0]}: {after[1]}"

    if before[0] == "no_crash":
        # Non-crashing cases must behave IDENTICALLY before and after.
        verdict = "OK (unchanged)" if before == after else "MISMATCH -- regression!"
        ok = (before == after)
    else:
        # Crashing cases must now succeed gracefully, with the search space
        # correctly emptied (0 architectures kept -- a zero/negative budget
        # legitimately means zero architectures fit, not an error).
        ok = (after[0] == "no_crash" and after[1] == 0)
        verdict = "OK (crash fixed, 0 kept)" if ok else "STILL BROKEN"

    all_ok = all_ok and ok
    print(f"{label:45s} {before_str:25s} {after_str:25s} {verdict}")

print("-" * 115)
print(f"\nOVERALL: {'ALL 5 CASES PASS' if all_ok else 'REGRESSION DETECTED'}")
