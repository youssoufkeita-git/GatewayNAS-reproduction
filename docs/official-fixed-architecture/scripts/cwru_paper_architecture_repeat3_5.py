"""
100% official paper + official repo. No stratified pipeline, no manifests, no
reconstruction of our own: this uses docs/official-fixed-architecture/scripts/GatewayNAS.py,
the same plain official file (no split parameter) already verified for the VWW,
CIFAR-10, and Melanoma fixed-architecture checks.

This script follows the same fixed-architecture protocol: Algorithm 1-3 search
is not run. The architecture is fixed directly to the paper's own reported
architecture for CWRU, (k=6, c=4), Table VIII, 99.5% claimed accuracy, and
trained directly, repeated N_REPEATS times, to observe the result.

PROTOCOL CORRECTION vs. the earlier VWW/CIFAR-10/Melanoma scripts: those three
used batch_size=16 and val_split=0.3 for final training, carried over by
mistake from the search-phase convention. The paper's own stated final-training
protocol (Section V-D) is batch_size=128, a 10% validation split, learning
rate 1e-2, and 100 epochs (500 for time series). This script uses that
corrected protocol from the start: batch_size=128, epochs=500, and val_split
left at the constructor's own default (0.1 = 10%), not overridden to 0.3.

Data: x_train.npy / y_train.npy / x_test.npy / y_test.npy, raw (not
min-max normalized), from CWRU_unnormalized_backup/. The normalized [0,1]
version in the sibling CWRU/ folder was an earlier ablation (Run 5) testing
whether added normalization helps -- not something the official GatewayNAS.py
model() does itself (verified by inspection: no Rescaling/Normalization layer,
only BatchNormalization() between conv layers, which normalizes activations,
not raw input). For "nothing else changed", the raw, un-normalized data is
the correct choice.

Mechanism: identical to the three validated image-dataset scripts -- write
resulting_architecture.json with the target (k,c) directly (no search process
runs at all), then call the real, unmodified train_resulting_architecture and
test_tflite_model methods, exactly as published, never re-implemented.

Each repeat's outputs are saved into its own repeat_N/ subfolder (prefixed
cwru_ to avoid colliding with the other three datasets' repeat_N/ folders
already in this same directory).
"""
import sys, os, datetime, subprocess, re, json, shutil, inspect
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from GatewayNAS import GatewayNAS

# --- Real CWRU data, raw (not normalized) -- see docstring for why this folder, not the sibling CWRU/ ---
DATA_DIR = '/home/youss/workspace/GatewayNAS/active/datasets/CWRU_unnormalized_backup'

# Search-stage constraints: unused here since no search runs, kept generous and inert.
ram_upper_bound = 40960
flash_upper_bound = 131072
MACC_upper_bound = 2740000
peak_power_consumption = 2.8

PAPER_ARCH = {"k": 6, "c": 4}   # paper's own CWRU architecture (Table VIII)
PAPER_CLAIMED_ACCURACY = 0.995
N_REPEATS = 3   # this run performs REPEATS 3, 4 and 5, completing the series at 5 total (matching VWW/CIFAR-10/Melanoma)
REPEAT_OFFSET = 2  # so this run's three repeats are labeled/saved as "3", "4" and "5", not "1", "2" and "3"

run_dir = os.getcwd()
print(f"=== 100% official paper + official repo: CWRU, fixed architecture (k=6,c=4), REPEATS 3, 4 and 5 (completing the series at N=5) ===")
print(f"No search is run. resulting_architecture.json is written directly to {PAPER_ARCH} before each repeat.")
print(f"Paper's claimed accuracy for this architecture: {PAPER_CLAIMED_ACCURACY*100:.1f}%")
print(f"Corrected final-training protocol: batch_size=128, val_split=0.1 (constructor default), epochs=500.\n")

for fname in ["x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy"]:
    fpath = os.path.join(DATA_DIR, fname)
    if not os.path.isfile(fpath):
        print(f"ERROR: expected data file not found: {fpath}")
        sys.exit(1)

X_train = np.load(os.path.join(DATA_DIR, "x_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_test = np.load(os.path.join(DATA_DIR, "x_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
print(f"Loaded data: x_train {X_train.shape} ({X_train.dtype}, range [{X_train.min():.3f}, {X_train.max():.3f}]), "
      f"y_train {y_train.shape}")
print(f"             x_test {X_test.shape}, y_test {y_test.shape}\n")

nas = GatewayNAS(
    ram_upper_bound, flash_upper_bound, MACC_upper_bound,
    peak_power_consumption, peak_power_consumption * 100 * 3600, 100 * 3600,  # generous, unused budget -- no search runs
    x=X_train, y=y_train,
    # val_split intentionally NOT passed -- uses the constructor's own default, 0.1 (10%),
    # matching the paper's stated final-training protocol.
)

accepts_split = "split" in inspect.signature(nas.load_training_and_validation_sets).parameters
print(f"GatewayNAS.py load_training_and_validation_sets has a split= parameter: {accepts_split}")
if accepts_split:
    print("ERROR: this is NOT the plain official file -- it has a split parameter, which means the")
    print("stratified version is present instead. Per instruction, this run must use the official,")
    print("unmodified GatewayNAS.py. Aborting.")
    sys.exit(1)
print("Confirmed: plain official code, val_split-based split (no seed, as the official file itself has), no manifests.\n")

results = []
for rep in range(N_REPEATS):
    rep_num = rep + 1 + REPEAT_OFFSET
    print(f"\n{'='*70}\n=== Repeat {rep_num} of 5 ===\n{'='*70}")

    with open(os.path.join(run_dir, "resulting_architecture.json"), "w") as fp:
        json.dump(PAPER_ARCH, fp)
    print(f"resulting_architecture.json set to {PAPER_ARCH} (no search -- fixed directly)")

    print(f"\n--- Training (500 epochs, batch_size=128, learning_rate=0.01, official time-series split) ---")
    train_start = datetime.datetime.now()
    nas.train_resulting_architecture(batch_size=128, learning_rate=0.01, epochs=500)
    train_end = datetime.datetime.now()
    train_elapsed = (train_end - train_start).total_seconds()
    print(f"Training wall-clock: {train_elapsed:.1f}s ({train_elapsed/3600:.2f}h)")

    print(f"\n--- Test-set evaluation (held-out test set) ---")
    test_accuracy = nas.test_tflite_model(x=X_test, y=y_test)
    print(f"Repeat {rep_num} result: test accuracy = {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

    repeat_dir = os.path.join(run_dir, f"cwru_repeat_{rep_num}")
    os.makedirs(repeat_dir, exist_ok=True)
    for fname in ["resulting_architecture.json", "resulting_model.h5", "resulting_model.tflite"]:
        src = os.path.join(run_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(repeat_dir, fname))

    ram, flash = None, None
    tflite_path = os.path.join(repeat_dir, "resulting_model.tflite")
    if os.path.isfile(tflite_path) and os.path.isfile(os.path.join(run_dir, "stm32tflm")):
        proc = subprocess.Popen(["./stm32tflm", os.path.relpath(tflite_path, run_dir)], stdout=subprocess.PIPE, cwd=run_dir)
        try:
            outs, _ = proc.communicate(timeout=30)
            print(f"Raw stm32tflm output: {outs}")
            nums = re.findall(r'\d+', str(outs))
            if len(nums) >= 2:
                flash, ram = nums[0], nums[1]
                print(f"Flash: {flash} bytes, RAM: {ram} bytes")
        except subprocess.TimeoutExpired:
            proc.kill()
            print("stm32tflm timed out")

    results.append({"repeat": rep_num, "test_accuracy": test_accuracy, "train_wallclock_s": train_elapsed,
                     "flash_bytes": flash, "ram_bytes": ram})
    print(f"Repeat {rep_num} outputs saved to {repeat_dir}/")

print(f"\n\n{'='*70}\n=== Summary: this run (repeats 3, 4, 5) ===\n{'='*70}")
for r in results:
    print(f"  Repeat {r['repeat']}: {r['test_accuracy']*100:.2f}%  "
          f"(train {r['train_wallclock_s']/3600:.2f}h, Flash={r['flash_bytes']}, RAM={r['ram_bytes']})")

print(f"\n{'='*70}\n=== Combined summary: CWRU, official code, (k=6,c=4), all 5 repeats ===\n{'='*70}")
print(f"NOTE: repeats 1 and 2's numbers below are the already-known values from the earlier run,")
print(f"not re-measured here -- included only so the combined view doesn't need manual copy-pasting.")
all_accs = {1: 0.9541666666666667, 2: 0.9291666666666667}  # full precision, from the real repeat 1/2 log
for r in results:
    all_accs[r["repeat"]] = r["test_accuracy"]
for rep_n in sorted(all_accs):
    print(f"  Repeat {rep_n}: {all_accs[rep_n]*100:.2f}%")
import statistics
vals = list(all_accs.values())
print(f"\nMean: {statistics.mean(vals)*100:.2f}%  Spread (max-min): {(max(vals)-min(vals))*100:.2f} pp  "
      f"Std: {statistics.stdev(vals)*100:.2f} pp")
print(f"\nPaper's claimed accuracy for (6,4): {PAPER_CLAIMED_ACCURACY*100:.1f}%")
