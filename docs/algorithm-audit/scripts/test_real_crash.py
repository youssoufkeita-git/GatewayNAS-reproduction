"""
Executes the ACTUAL official GatewayNAS.limit_search_space_according_gateway_resources
method (unmodified source, imported directly from the cloned repo), with only the
TensorFlow-heavy internal calls (build_search_space, evaluate_time_per_epoch_of_...)
monkey-patched to return controlled, instant values. This runs the real lines 325-357,
not a re-transcription.
"""
import sys, os, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # GatewayNAS.py is expected alongside this script

# Stub out heavy TF/keras imports before importing GatewayNAS.py, since we never
# reach any code path that uses them once build_search_space/evaluate_time_per_epoch
# are monkey-patched.
import types
for mod_name in ["tensorflow_model_optimization.python.core.keras.compat",
                  "tensorflow_model_optimization", "tensorflow"]:
    sys.modules[mod_name] = types.ModuleType(mod_name)
sys.modules["tensorflow_model_optimization.python.core.keras.compat"].keras = types.ModuleType("keras")
sys.modules["tensorflow"].data = types.ModuleType("data")

from GatewayNAS import GatewayNAS

import numpy as np

def run_case(search_space_size, per_arch_time, per_arch_energy_per_time, time_budget, energy_budget, label):
    dummy_x = np.zeros((4, 8, 8, 3))
    dummy_y = np.zeros((4, 2))
    nas = GatewayNAS(max_ram=1, max_flash=1, max_macc=1,
                      peak_power_consumption=per_arch_energy_per_time,
                      energy_budget=energy_budget, time_budget=time_budget,
                      x=dummy_x, y=dummy_y, path_to_images=None)
    nas.epochs_to_evaluate = 3
    nas.start_time = datetime.datetime.now()  # elapsed_time ~ 0 for this controlled test

    # Monkey-patch the two expensive methods with controlled instant stand-ins,
    # leaving limit_search_space_according_gateway_resources (lines 325-357) untouched.
    nas.search_space = [(k, 0) for k in range(1, search_space_size + 1)]
    nas.build_search_space = lambda: None  # search_space already set above
    nas.architecture_with_max_params = (search_space_size, 0)
    nas.evaluate_time_per_epoch_of_architecture_with_most_params = lambda: per_arch_time / nas.epochs_to_evaluate

    print(f"\n--- {label} ---")
    try:
        nas.limit_search_space_according_gateway_resources()
        print(f"RESULT: no crash. Final |search_space| = {len(nas.search_space)}")
    except Exception as e:
        print(f"RESULT: CRASHED -> {type(e).__name__}: {e}")

# Case 1: comfortable budget, expect normal cropping, no crash
run_case(search_space_size=50, per_arch_time=30.0, per_arch_energy_per_time=3.0,
          time_budget=1000.0, energy_budget=1000.0, label="Comfortable budget")

# Case 2: budget too small for even 1 architecture -> expected crash per Finding C.2
run_case(search_space_size=50, per_arch_time=30.0, per_arch_energy_per_time=3.0,
          time_budget=5.0, energy_budget=5.0, label="Budget below cost of 1 architecture")

# Case 3: budget exactly 0
run_case(search_space_size=50, per_arch_time=30.0, per_arch_energy_per_time=3.0,
          time_budget=0.0, energy_budget=0.0, label="Zero budget")

print("\n\n=== Boundary refinement: exactly where does the crash trigger? ===")
run_case(search_space_size=50, per_arch_time=30.0, per_arch_energy_per_time=3.0,
          time_budget=0.001, energy_budget=0.001, label="Tiny but strictly positive budget (0.001)")
run_case(search_space_size=50, per_arch_time=30.0, per_arch_energy_per_time=3.0,
          time_budget=1e-9, energy_budget=1e-9, label="Extremely tiny positive budget (1e-9)")
