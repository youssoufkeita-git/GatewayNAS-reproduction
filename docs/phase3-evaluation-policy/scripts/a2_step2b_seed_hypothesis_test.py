"""
A.2 Step 2b -- Minimal-hypothesis seed test: does seeding random/numpy/TF from
OUR OWN driver script, right before each run, already make the official,
UNMODIFIED GatewayNAS.py's evaluation deterministic -- with ZERO changes to
GatewayNAS.py itself (not even a dedicated A.2 copy)?

This is the cheapest possible test of the seeding hypothesis, done before
building any patched copy, per the "verify before assuming" discipline: if
this already works, no GatewayNAS.py copy is ever needed for A.2. If it does
NOT work, that is itself an informative, real result (not a failure) -- it
would mean the non-determinism lives somewhere a driver-level seed can't
reach (e.g. thread-scheduling-dependent floating-point reduction order in
oneDNN's multi-threaded CPU ops -- note the very first line TensorFlow itself
prints on this machine: "oneDNN custom operations are on. You may see
slightly different numerical results due to floating-point round-off errors
from different computation orders." This is a real, CPU-specific source of
non-determinism, independent of any random seed, and worth naming explicitly
before running rather than assuming "CPU-only" implies "seed-controllable.")

PROTOCOL: the exact SAME seed value (42) is set -- random.seed, np.random.seed,
tf.random.set_seed -- immediately before EACH of the 10 repetitions of the
identical (k=7,c=2) evaluation used in Step 2. If seeding truly makes this
deterministic, all 10 traces should be near-identical (ideally bit-identical).
If they are not, the std will remain close to Step 2's unseeded 0.0105,
telling us seeding alone did not help.

Everything else is identical to Step 2 (measure_architecture's per-run body,
replicated here only because per-run seed injection needs a hook that
function doesn't expose -- GatewayNAS.py, official and unmodified, is called
exactly the same way).
"""
import sys, os, random, time, inspect
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from GatewayNAS import GatewayNAS

# --- Real, verified VWW search constraints (unchanged) ---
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
SEED = 42

print("=== A.2 Step 2b: minimal-hypothesis seed test (NO GatewayNAS.py changes) ===")
print(f"Architecture: (k={ARCH_K}, c={ARCH_C})  N_RUNS={N_RUNS}  SEED={SEED} (same value, every run)")
print("CAUTION (worth stating before running, not after): this machine's TensorFlow")
print("already prints, on every import: \"oneDNN custom operations are on. You may")
print("see slightly different numerical results due to floating-point round-off")
print("errors from different computation orders.\" This is a real, CPU-specific,")
print("thread-scheduling-dependent source of non-determinism that a random seed")
print("does NOT control. If this test fails to reproduce identical traces, that is")
print("a plausible reason -- not a bug in the seeding code.\n")

if not os.path.isdir(path_to_training_set):
    print(f"ERROR: path_to_training_set does not exist: {path_to_training_set}")
    sys.exit(1)

import tensorflow as tf

nas = GatewayNAS(
    ram_upper_bound, flash_upper_bound, MACC_upper_bound,
    peak_power_consumption, energy_budget, time_budget,
    path_to_images=path_to_training_set,
    val_split=val_split, cache=cache, input_shape=input_shape,
)

accepts_split = "split" in inspect.signature(nas.load_training_and_validation_sets).parameters
print(f"GatewayNAS.py supports split= parameter: {accepts_split} (must be True for this to be valid)\n")

traces = []
t_start = time.time()
for run in range(N_RUNS):
    # Seed all three RNG sources identically before EVERY run -- the core of
    # the hypothesis under test. No modification to GatewayNAS.py.
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    if accepts_split:
        train_ds, validation_ds = nas.load_training_and_validation_sets(nas.search_batch_size, cache=nas.cache, split="nas")
    else:
        train_ds, validation_ds = nas.load_training_and_validation_sets(nas.search_batch_size, cache=nas.cache)
    model = nas.model(ARCH_K, ARCH_C)[0]
    import tensorflow_model_optimization as tfmot
    model = tfmot.quantization.keras.quantize_model(model)
    nas.compile_model(model, nas.search_learning_rate)

    trace = []
    for epoch in range(EPOCHS_PER_RUN):
        hist = model.fit(train_ds, epochs=1, validation_data=validation_ds, validation_freq=1)
        trace.append(hist.history['val_accuracy'][0])
    traces.append(trace)
    print(f"  run {run}: {trace}")

elapsed = time.time() - t_start
traces = np.array(traces)

print(f"\ndone: {len(traces)}/{N_RUNS} runs, {elapsed:.1f}s wall-clock")

max_per_run = traces.max(axis=1)
print(f"\n=== A.2 Step 2b results ===")
print(f"Per-run max_val_acc: {[round(float(v), 6) for v in max_per_run]}")
print(f"Mean: {max_per_run.mean():.6f}  Std: {max_per_run.std(ddof=1):.6f}")

# Are the traces actually identical (or near-identical) across runs?
max_pairwise_diff = 0.0
for epoch_idx in range(EPOCHS_PER_RUN):
    col = traces[:, epoch_idx]
    spread = col.max() - col.min()
    max_pairwise_diff = max(max_pairwise_diff, spread)
    print(f"Epoch {epoch_idx}: min={col.min():.6f}  max={col.max():.6f}  spread={spread:.6f}")

print(f"\n=== Comparison to Step 2 (unseeded) baseline ===")
print(f"Step 2 (unseeded):  mean=0.6344  std=0.0105")
print(f"Step 2b (seeded):   mean={max_per_run.mean():.4f}  std={max_per_run.std(ddof=1):.4f}")
print(f"Largest spread observed at any single epoch across the 10 'identically'-seeded runs: {max_pairwise_diff:.6f}")

if max_pairwise_diff < 1e-4:
    print("\nCONCLUSION: runs are effectively IDENTICAL -- driver-level seeding (no GatewayNAS.py")
    print("changes) already achieves determinism on this CPU-only machine. No dedicated A.2 copy needed.")
elif max_per_run.std(ddof=1) < 0.0105 * 0.3:
    print("\nCONCLUSION: seeding substantially REDUCES variance (std dropped by >70%) but runs are not")
    print("bit-identical -- some residual non-determinism remains (plausibly oneDNN thread-order effects).")
    print("Worth documenting as a partial effect; may still be useful for Algorithm 3's search.")
else:
    print("\nCONCLUSION: seeding from the driver did NOT meaningfully reduce variance vs. the unseeded")
    print("Step 2 baseline. np.random.seed()+tf.random.set_seed() alone is NOT sufficient here.")
    print("Next: investigate a dedicated, explicitly deterministic-ops GatewayNAS.py copy")
    print("(tf.config.experimental.enable_op_determinism(), PYTHONHASHSEED, single-threaded oneDNN)")
    print("rather than assuming a plain seed call would have been enough.")
