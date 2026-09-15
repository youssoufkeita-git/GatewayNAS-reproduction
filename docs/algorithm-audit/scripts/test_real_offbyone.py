"""
Cross-check the '+1' claim by running the ACTUAL official method
(limit_search_space_according_gateway_resources) across many budget/cost
configurations, and comparing its output count against the paper's literal
incremental-check formula, computed independently, for the SAME inputs.
"""
import sys, os, datetime, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # GatewayNAS.py is expected alongside this script
import types
for mod_name in ["tensorflow_model_optimization.python.core.keras.compat",
                  "tensorflow_model_optimization", "tensorflow"]:
    sys.modules[mod_name] = types.ModuleType(mod_name)
sys.modules["tensorflow_model_optimization.python.core.keras.compat"].keras = types.ModuleType("keras")
sys.modules["tensorflow"].data = types.ModuleType("data")
import numpy as np
from GatewayNAS import GatewayNAS

def real_method_count(search_space_size, t_per_epoch, peak_power, time_budget, energy_budget, epochs_to_evaluate=3):
    dummy_x = np.zeros((4, 8, 8, 3)); dummy_y = np.zeros((4, 2))
    nas = GatewayNAS(max_ram=1, max_flash=1, max_macc=1,
                      peak_power_consumption=peak_power,
                      energy_budget=energy_budget, time_budget=time_budget,
                      x=dummy_x, y=dummy_y, path_to_images=None)
    nas.epochs_to_evaluate = epochs_to_evaluate
    nas.start_time = datetime.datetime.now()
    nas.search_space = [(k, 0) for k in range(1, search_space_size + 1)]
    nas.build_search_space = lambda: None
    nas.architecture_with_max_params = (search_space_size, 0)
    nas.evaluate_time_per_epoch_of_architecture_with_most_params = lambda: t_per_epoch
    try:
        nas.limit_search_space_according_gateway_resources()
        return len(nas.search_space)
    except IndexError:
        return -1  # crash marker

def paper_formula_count(search_space_size, t_bar_full, e_bar_full, xi_time, xi_energy):
    count = 0
    for _ in range(search_space_size):
        if count * t_bar_full <= xi_time and count * e_bar_full <= xi_energy:
            count += 1
        else:
            break
    return count

rng = random.Random(42)
N = 500
mismatches = 0
crash_cases = 0
diffs = {}
for trial in range(N):
    size = rng.randint(2, 100)
    t_per_epoch = rng.uniform(1.0, 20.0)
    epochs = 3
    peak_power = rng.uniform(1.0, 6.0)
    t_bar_full = epochs * t_per_epoch
    e_bar_full = epochs * peak_power * t_per_epoch
    xi_time = rng.uniform(2 * t_bar_full, t_bar_full * size * 1.2)   # keep budget comfortably positive to avoid the C.2 crash edge here
    xi_energy = rng.uniform(2 * e_bar_full, e_bar_full * size * 1.2)

    real_n = real_method_count(size, t_per_epoch, peak_power, xi_time, xi_energy, epochs)
    paper_n = paper_formula_count(size, t_bar_full, e_bar_full, xi_time, xi_energy)

    if real_n == -1:
        crash_cases += 1
        continue
    d = paper_n - real_n
    diffs[d] = diffs.get(d, 0) + 1
    if d != 1:
        mismatches += 1

print(f"Trials: {N}  (crash cases excluded from diff stats: {crash_cases})")
print("Distribution of (paper_formula_count - real_method_count):")
for d in sorted(diffs):
    print(f"  diff = {d:+d} : {diffs[d]} trials")
print(f"Trials where diff != +1: {mismatches}")
