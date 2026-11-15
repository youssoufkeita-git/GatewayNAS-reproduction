"""
A.2 Step 2 -- Unseeded reproducibility baseline.

Measures the CURRENT, UNMODIFIED official evaluation protocol
(evaluate_architecture_process: 1 model, 3 sequential epochs, max val_acc)
repeated N_RUNS independent times on ONE fixed, real architecture -- with NO
seeding whatsoever. No np.random.seed(), no tf.random.set_seed(), no change
to GatewayNAS.py. This establishes the baseline stochasticity that the A.2
(seed control) experiment is trying to reduce, BEFORE any seed is introduced
(Step 3), so the eventual comparison is unseeded -> seeded on an identical
protocol, not old-method -> new-method-with-other-changes.

Reuses measure_architecture() from measure_noise_decomposition_v5.py
unchanged (already verified, already fixed to detect and pass split="nas"
against the stratified GatewayNAS.py) -- no new measurement logic is
introduced here, only a minimal single-architecture driver around it.

Architecture chosen: (k=7, c=2), the official VWW baseline -- identical to
"C_large" in the earlier Phase-3 ranking-stability study, so this run also
serves as an independent replication check against the already-published
corrected-pipeline numbers for that architecture (Policy A mean 0.6327,
std 0.0146, dispersion ratio 0.58, N=10, real hardware).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from GatewayNAS import GatewayNAS
from measure_noise_decomposition_v5 import measure_architecture, descriptive_variance_report, policy_report

# --- Real, verified VWW search constraints (unchanged throughout this project) ---
ram_upper_bound = 40960
flash_upper_bound = 131072
MACC_upper_bound = 2740000
peak_power_consumption = 2.8
time_budget = 60 * 60 * 60 * 6
energy_budget = time_budget * peak_power_consumption
val_split = 0.3
cache = False
input_shape = (50, 50, 3)
path_to_training_set = '/home/youss/workspace/GatewayNAS/archive/vww_datasets_reconstructed/visual_wake_words_full/maxi_train'

ARCH_K, ARCH_C = 7, 2
N_RUNS = 10
EPOCHS_PER_RUN = 3

print("=== A.2 Step 2: Unseeded reproducibility baseline ===")
print(f"Architecture: (k={ARCH_K}, c={ARCH_C}) -- the official VWW baseline")
print(f"N_RUNS={N_RUNS}, epochs_per_run={EPOCHS_PER_RUN}")
print("No np.random.seed(), no tf.random.set_seed(), no seeding of any kind is used")
print("anywhere in this script or in GatewayNAS.py -- this measures the CURRENT,")
print("UNMODIFIED official behavior, exactly as the real search already runs it.\n")

if not os.path.isdir(path_to_training_set):
    print(f"ERROR: path_to_training_set does not exist: {path_to_training_set}")
    sys.exit(1)

nas = GatewayNAS(
    ram_upper_bound, flash_upper_bound, MACC_upper_bound,
    peak_power_consumption, energy_budget, time_budget,
    path_to_images=path_to_training_set,
    val_split=val_split, cache=cache, input_shape=input_shape,
)

traces, meta = measure_architecture(nas, k=ARCH_K, c=ARCH_C, n_runs=N_RUNS, epochs_per_run=EPOCHS_PER_RUN)

descriptive_variance_report(traces, label=f"(k={ARCH_K},c={ARCH_C}) UNSEEDED baseline")
policy_report(traces)

max_per_run = traces.max(axis=1)
print(f"\n=== A.2 Step 2 summary: per-run max_val_acc (the official metric) ===")
print(f"Values: {[round(float(v), 4) for v in max_per_run]}")
print(f"Mean: {max_per_run.mean():.4f}  Std: {max_per_run.std(ddof=1):.4f}")
print(f"\nModels created: {meta['n_models_created']}  Failures: {meta['n_failed']}  "
      f"Wall-clock: {meta['elapsed_s']:.1f}s ({meta['elapsed_s']/60:.1f} min)")
print(f"\nThis Mean/Std pair is the UNSEEDED baseline. Step 3 will repeat this exact")
print(f"protocol with seeds fixed, on a dedicated A.2 copy of GatewayNAS.py -- the")
print(f"official one used here is never modified.")
