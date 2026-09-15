"""
Tests the REACTIVE memory-protection mechanism claimed for Finding B.1 by calling
the ACTUAL, UNMODIFIED evaluate_params_of_architecture method (not a re-transcription
of its logic). Only evaluate_params_of_architecture_process -- the inner method that
does the real TensorFlow training -- is monkey-patched to simulate an OOM-style
subprocess kill. The wrapper method (evaluate_params_of_architecture) itself, including
its Process/Queue creation and its empty-queue fallback to params=0, is executed exactly
as written in the official source.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # GatewayNAS.py is expected alongside this script
import types
for mod_name in ["tensorflow_model_optimization.python.core.keras.compat",
                  "tensorflow_model_optimization", "tensorflow"]:
    sys.modules[mod_name] = types.ModuleType(mod_name)
sys.modules["tensorflow_model_optimization.python.core.keras.compat"].keras = types.ModuleType("keras")
sys.modules["tensorflow"].data = types.ModuleType("data")
import numpy as np
from GatewayNAS import GatewayNAS

dummy_x = np.zeros((4, 8, 8, 3)); dummy_y = np.zeros((4, 2))
nas = GatewayNAS(max_ram=1, max_flash=1, max_macc=1,
                  peak_power_consumption=1.0, energy_budget=1.0, time_budget=1.0,
                  x=dummy_x, y=dummy_y, path_to_images=None)

# Monkey-patch ONLY the inner TensorFlow-heavy method to simulate an OOM-killed
# subprocess (os._exit with the SIGKILL exit code, 137, and no q.put(...) call --
# exactly what an OS out-of-memory kill looks like from the parent's perspective).
def simulated_oom_kill(self, q, k, c):
    os._exit(137)
nas.evaluate_params_of_architecture_process = types.MethodType(simulated_oom_kill, nas)

# Call the REAL, UNMODIFIED wrapper method exactly as written in GatewayNAS.py
# (lines 264-274) -- its Process/Queue creation and empty-queue fallback are untouched.
params = nas.evaluate_params_of_architecture(5, 3)

print(f"Real evaluate_params_of_architecture(k=5, c=3) returned: {params}")
print(f"Would be treated as feasible? {'YES (BUG)' if params != 0 else 'NO -- correctly treated as infeasible'}")
