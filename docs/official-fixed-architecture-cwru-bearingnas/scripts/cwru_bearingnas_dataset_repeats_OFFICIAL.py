"""
CWRU fixed-architecture check, dataset built with BearingNAS's own released script.

Question: how much of the gap between this reproduction's CWRU results and the
paper's claimed 99.5% (architecture (k=6, c=4), Table VIII) comes from the way the
CWRU dataset was built, rather than from the training?

What changes compared to the earlier CWRU fixed-architecture check (see
docs/official-fixed-architecture/): ONLY the dataset. Everything else is identical:
same plain official GatewayNAS.py (no split parameter), same fixed architecture,
batch_size=128, val_split left at the constructor default (0.1), 500 epochs,
learning rate 0.01, raw (not normalized) data, 5 repeats.

The dataset comes from build_numpy_dataset.py in the public BearingNAS repository
(same author group, github.com/AndreaMattiaGaravagno/BearingNAS), run unmodified.
As written in that script (and not as described in the BearingNAS paper text), it:
  - reads the fan-end channel (variable X..._FE_time), not the drive-end channel;
  - does not resample the Normal recording (97.mat, native 48 kHz);
  - takes 200 non-overlapping 512-sample segments per class (2,000 in total);
  - shuffles segments randomly per class, then keeps 160 for training and 40 for
    testing (80/20); the 10% validation split is carved out of the training set
    by GatewayNAS.py itself.

The shuffle in that script is not seeded, so building the dataset gives one random
draw. Build it ONCE and keep the files: all 5 repeats then use exactly the same
dataset, so the spread between repeats reflects training variability only, as in the
earlier CWRU check.

Data-format step (not part of the algorithm): the BearingNAS script saves float64
arrays; they are cast to float32 in memory here, the same dtype as the earlier
CWRU data. The files on disk are not modified.

Mechanism: identical to the validated fixed-architecture scripts. Algorithm 1-3
search never runs. resulting_architecture.json is written directly with the paper's
(k, c), then the real, unmodified train_resulting_architecture and
test_tflite_model methods are called as published, never re-implemented.

Each repeat's outputs are saved in cwru_bnas_repeat_N/, a prefix that does not
collide with the cwru_repeat_N/ folders of the earlier CWRU check.
"""
import sys, os, datetime, subprocess, re, json, shutil, inspect, hashlib, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from GatewayNAS import GatewayNAS

# Folder where build_numpy_dataset.py (BearingNAS) was run, containing the four .npy files.
DATA_DIR = '/home/youss/workspace/GatewayNAS/active/datasets/CWRU_bearingnas_script'

# Search-stage constraints: unused here since no search runs, kept generous and inert.
ram_upper_bound = 40960
flash_upper_bound = 131072
MACC_upper_bound = 2740000
peak_power_consumption = 2.8

PAPER_ARCH = {"k": 6, "c": 4}   # paper's own CWRU architecture (Table VIII)
PAPER_CLAIMED_ACCURACY = 0.995
N_REPEATS = 5

run_dir = os.getcwd()
print("=== CWRU, fixed architecture (k=6,c=4), dataset built by BearingNAS's released script, N_REPEATS=5 ===")
print(f"No search is run. resulting_architecture.json is written directly to {PAPER_ARCH} before each repeat.")
print(f"Paper's claimed accuracy for this architecture: {PAPER_CLAIMED_ACCURACY*100:.1f}%")
print("Final-training protocol, identical to the earlier CWRU check: batch_size=128, val_split=0.1 (constructor default), epochs=500, lr=0.01.\n")

paths = {n: os.path.join(DATA_DIR, n) for n in ["x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy"]}
for n, p in paths.items():
    if not os.path.isfile(p):
        print(f"ERROR: expected data file not found: {p}")
        print("Build the dataset first with BearingNAS's build_numpy_dataset.py (see the instructions given with this script).")
        sys.exit(1)

X_train = np.load(paths["x_train.npy"]); y_train = np.load(paths["y_train.npy"])
X_test = np.load(paths["x_test.npy"]);   y_test = np.load(paths["y_test.npy"])
print(f"On disk: x_train {X_train.shape} {X_train.dtype}, y_train {y_train.shape} {y_train.dtype}; "
      f"x_test {X_test.shape} {X_test.dtype}, y_test {y_test.shape} {y_test.dtype}")

if X_train.ndim != 4 or X_train.shape[1:] != (1, 512, 1) or y_train.ndim != 2 or y_train.shape[1] != 10:
    print("ERROR: unexpected data layout. Expected x of shape (N, 1, 512, 1) and one-hot y of shape (N, 10).")
    sys.exit(1)

X_train = X_train.astype("float32"); y_train = y_train.astype("float32")
X_test = X_test.astype("float32");   y_test = y_test.astype("float32")

print(f"Cast to float32 in memory. x_train range [{X_train.min():.3f}, {X_train.max():.3f}]")
print(f"Segments per class, train: {y_train.sum(axis=0).astype(int).tolist()}")
print(f"Segments per class, test:  {y_test.sum(axis=0).astype(int).tolist()}")
print("(Expected from BearingNAS's script: 160 per class in train, 40 per class in test.)")
with open(paths["x_train.npy"], "rb") as fh:
    print(f"Dataset fingerprint (md5 of x_train.npy): {hashlib.md5(fh.read()).hexdigest()}\n")

nas = GatewayNAS(
    ram_upper_bound, flash_upper_bound, MACC_upper_bound,
    peak_power_consumption, peak_power_consumption * 100 * 3600, 100 * 3600,  # generous, unused budget -- no search runs
    x=X_train, y=y_train,
    # val_split intentionally NOT passed -- uses the constructor's own default, 0.1 (10%).
)

accepts_split = "split" in inspect.signature(nas.load_training_and_validation_sets).parameters
print(f"GatewayNAS.py load_training_and_validation_sets has a split= parameter: {accepts_split}")
if accepts_split:
    print("ERROR: this is NOT the plain official file (a split parameter is present). Aborting.")
    sys.exit(1)
print("Confirmed: plain official code, val_split-based split (no seed, as the official file itself has), no manifests.\n")

results = []
for rep in range(N_REPEATS):
    rep_num = rep + 1
    print(f"\n{'='*70}\n=== Repeat {rep_num} of {N_REPEATS} ===\n{'='*70}")

    with open(os.path.join(run_dir, "resulting_architecture.json"), "w") as fp:
        json.dump(PAPER_ARCH, fp)
    print(f"resulting_architecture.json set to {PAPER_ARCH} (no search -- fixed directly)")

    print("\n--- Training (500 epochs, batch_size=128, learning_rate=0.01, official time-series split) ---")
    train_start = datetime.datetime.now()
    nas.train_resulting_architecture(batch_size=128, learning_rate=0.01, epochs=500)
    train_elapsed = (datetime.datetime.now() - train_start).total_seconds()
    print(f"Training wall-clock: {train_elapsed:.1f}s ({train_elapsed/3600:.2f}h)")

    print("\n--- Test-set evaluation (held-out test set) ---")
    test_accuracy = nas.test_tflite_model(x=X_test, y=y_test)
    print(f"Repeat {rep_num} result: test accuracy = {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

    repeat_dir = os.path.join(run_dir, f"cwru_bnas_repeat_{rep_num}")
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

print(f"\n\n{'='*70}\n=== Summary: CWRU, BearingNAS-built dataset, official code, (k=6,c=4), N={N_REPEATS} repeats ===\n{'='*70}")
for r in results:
    print(f"  Repeat {r['repeat']}: {r['test_accuracy']*100:.2f}%  "
          f"(train {r['train_wallclock_s']/3600:.2f}h, Flash={r['flash_bytes']}, RAM={r['ram_bytes']})")
accs = [r["test_accuracy"] for r in results]
print(f"\nRange: {min(accs)*100:.2f}% to {max(accs)*100:.2f}%  Spread (max-min): {(max(accs)-min(accs))*100:.2f} pp  "
      f"Mean: {statistics.mean(accs)*100:.2f}%  Std: {statistics.stdev(accs)*100:.2f} pp")
print(f"Paper's claimed accuracy for (6,4): {PAPER_CLAIMED_ACCURACY*100:.1f}%")
print("Earlier CWRU check (this reproduction's own dataset), for reference: 95.42, 92.92, 86.25, 97.50, 97.92 %")
