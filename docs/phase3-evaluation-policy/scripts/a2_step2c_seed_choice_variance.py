"""
A.2 Step 2c -- Does the CHOICE of seed value itself introduce variance
comparable to the natural unseeded run-to-run variance?

Step 2b already proved that a FIXED seed gives perfect within-seed determinism
(10/10 identical repetitions, std=0.0000). But Algorithm 3 evaluates each
candidate architecture only ONCE per search -- it never repeats a candidate
with a different seed to check consistency. So the real question for A.2 is
not "is one seed reproducible" (answered: yes) but "does picking a different
FIXED seed shift the result by an amount comparable to the natural unseeded
spread" -- if so, seed control has not removed uncertainty from Algorithm 3's
comparisons, it has merely relabeled it as 'seed-choice uncertainty' instead
of 'run-to-run uncertainty', which would still be an unresolved noise source
just as large, only now hidden by an illusion of determinism (each candidate
looks perfectly reproducible in isolation, while the search's decisions could
still flip depending on which seed happened to be chosen).

PROTOCOL: 4 NEW seed values (0, 1, 7, 2024), 2 repetitions each -- just enough
to reconfirm determinism holds for each new seed too, without re-spending the
budget already used to establish it thoroughly for seed=42 in Step 2b (10
reps, mean=0.591435, std=0.0000 -- reused here, not re-run). Same architecture
(k=7,c=2), same protocol, same real stratified pipeline as Steps 2 and 2b.
No GatewayNAS.py changes, same as Step 2b.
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
SEEDS_TO_TEST = [0, 1, 7, 2024]  # seed=42 already covered by Step 2b (10 reps, mean=0.591435, std=0.0000)
REPS_PER_SEED = 2
EPOCHS_PER_RUN = 3

# Reused from Step 2 (unseeded baseline, N=10) and Step 2b (seed=42, N=10) --
# not re-measured here, only compared against.
UNSEEDED_MEAN = 0.6344
UNSEEDED_STD = 0.0105
UNSEEDED_MIN = 0.6186
UNSEEDED_MAX = 0.6505
SEED_42_MEAN = 0.591435
SEED_42_STD = 0.0000

print("=== A.2 Step 2c: does the CHOICE of seed value matter? ===")
print(f"Architecture: (k={ARCH_K}, c={ARCH_C})  Seeds to test: {SEEDS_TO_TEST} (+ seed=42 reused from Step 2b)")
print(f"Reps per seed: {REPS_PER_SEED} (just enough to reconfirm determinism per seed)\n")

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
print(f"GatewayNAS.py supports split= parameter: {accepts_split} (must be True)\n")

def run_one(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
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
    return trace

per_seed_means = {42: SEED_42_MEAN}
t_start = time.time()
for seed in SEEDS_TO_TEST:
    print(f"--- seed={seed} ---")
    reps = []
    for r in range(REPS_PER_SEED):
        trace = run_one(seed)
        reps.append(max(trace))
        print(f"  rep {r}: trace={[round(v,6) for v in trace]}  max={max(trace):.6f}")
    spread = max(reps) - min(reps)
    print(f"  determinism check: spread across {REPS_PER_SEED} reps = {spread:.6f} "
          f"({'CONFIRMED deterministic' if spread < 1e-4 else 'NOT deterministic for this seed!'})")
    per_seed_means[seed] = reps[0]

elapsed = time.time() - t_start
print(f"\ndone: {len(SEEDS_TO_TEST)} new seeds x {REPS_PER_SEED} reps = {len(SEEDS_TO_TEST)*REPS_PER_SEED} runs, {elapsed:.1f}s wall-clock")

means_array = np.array(list(per_seed_means.values()))
print(f"\n=== A.2 Step 2c summary: per-seed mean max_val_acc (5 seeds total) ===")
for seed, m in per_seed_means.items():
    print(f"  seed={seed}: {m:.6f}")

print(f"\nAcross-seed mean:  {means_array.mean():.6f}")
print(f"Across-seed std:   {means_array.std(ddof=1):.6f}")
print(f"Across-seed range: [{means_array.min():.6f}, {means_array.max():.6f}]")

print(f"\n=== Comparison to the unseeded baseline (Step 2, N=10 independent runs) ===")
print(f"Unseeded:            mean={UNSEEDED_MEAN:.4f}  std={UNSEEDED_STD:.4f}  range=[{UNSEEDED_MIN}, {UNSEEDED_MAX}]")
print(f"Across 5 fixed seeds: mean={means_array.mean():.4f}  std={means_array.std(ddof=1):.4f}  "
      f"range=[{means_array.min():.4f}, {means_array.max():.4f}]")

ratio = means_array.std(ddof=1) / UNSEEDED_STD if UNSEEDED_STD > 0 else float('inf')
print(f"\nAcross-seed std / unseeded std ratio: {ratio:.2f}")
if ratio > 0.7:
    print("\nCONCLUSION: the choice of seed value introduces variance COMPARABLE to the natural")
    print("unseeded run-to-run variance. Seed control does NOT reduce uncertainty for Algorithm 3's")
    print("purposes -- it only relabels 'run-to-run noise' as 'seed-choice noise', hidden behind an")
    print("illusion of per-candidate determinism. A dedicated seeded GatewayNAS.py copy would not be")
    print("expected to produce a more reliable search on this basis alone.")
elif ratio > 0.3:
    print("\nCONCLUSION: seed choice introduces a MODERATE amount of variance -- meaningfully smaller")
    print("than unseeded noise, but not negligible. Seed control provides a partial benefit at best.")
else:
    print("\nCONCLUSION: seed choice introduces LITTLE variance relative to unseeded noise -- seed")
    print("control looks like a genuinely promising lever. Worth proceeding to a dedicated A.2 copy")
    print("and a full search+final-training comparison.")
