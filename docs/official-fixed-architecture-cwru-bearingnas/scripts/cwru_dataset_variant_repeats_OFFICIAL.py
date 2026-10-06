"""
CWRU fixed-architecture check on a dataset variant, official code, 5 repeats.

This script is the generalized form of cwru_bearingnas_dataset_repeats_OFFICIAL.py: it
takes the folder holding the four .npy files and a short tag as arguments, so the same
protocol can be run on different CWRU dataset variants without editing the file.

Usage:
    python3 cwru_dataset_variant_repeats_OFFICIAL.py --data-dir <folder with x_train.npy ...> --tag <short_name>

Protocol, identical to the earlier CWRU checks: the plain official GatewayNAS.py (no split
parameter, checked at start-up), the paper's architecture (k=6, c=4) fixed directly with no
search, batch_size=128, val_split left at the constructor default (0.1), 500 epochs,
learning rate 0.01, raw data cast to float32 in memory, 5 repeats. Only the dataset changes.

Outputs: cwru_<tag>_repeat_N/ folders, and cwru_<tag>_header.txt with the dataset facts
(shapes, segments per class, md5 fingerprint, official-code check), so the header is kept
even if the live log is only followed with tail -f.
"""
import sys, os, datetime, subprocess, re, json, shutil, inspect, hashlib, statistics, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", required=True, help="folder containing x_train.npy, y_train.npy, x_test.npy, y_test.npy")
parser.add_argument("--tag", required=True, help="short name of the variant, used in output folder names")
args = parser.parse_args()
DATA_DIR = os.path.expanduser(args.data_dir)
TAG = args.tag

from GatewayNAS import GatewayNAS


# Search-stage constraints: unused here since no search runs, kept generous and inert.
ram_upper_bound = 40960
flash_upper_bound = 131072
MACC_upper_bound = 2740000
peak_power_consumption = 2.8

PAPER_ARCH = {"k": 6, "c": 4}   # paper's own CWRU architecture (Table VIII)
PAPER_CLAIMED_ACCURACY = 0.995
N_REPEATS = 5

run_dir = os.getcwd()
print(f"=== CWRU, fixed architecture (k=6,c=4), dataset variant '{TAG}' from {DATA_DIR}, N_REPEATS=5 ===")
print(f"No search is run. resulting_architecture.json is written directly to {PAPER_ARCH} before each repeat.")
print(f"Paper's claimed accuracy for this architecture: {PAPER_CLAIMED_ACCURACY*100:.1f}%")
print("Final-training protocol, identical to the earlier CWRU check: batch_size=128, val_split=0.1 (constructor default), epochs=500, lr=0.01.\n")

paths = {n: os.path.join(DATA_DIR, n) for n in ["x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy"]}
for n, p in paths.items():
    if not os.path.isfile(p):
        print(f"ERROR: expected data file not found: {p}")
        print("Build the dataset first (see the instructions given with this script).")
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
seg_train = y_train.sum(axis=0).astype(int).tolist(); seg_test = y_test.sum(axis=0).astype(int).tolist()
print(f"Segments per class, train: {seg_train}")
print(f"Segments per class, test:  {seg_test}")
with open(paths["x_train.npy"], "rb") as fh:
    md5 = hashlib.md5(fh.read()).hexdigest()
print(f"Dataset fingerprint (md5 of x_train.npy): {md5}\n")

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
with open(os.path.join(run_dir, f"cwru_{TAG}_header.txt"), "w") as hf:
    hf.write(f"tag: {TAG}\ndata_dir: {DATA_DIR}\nstarted: {datetime.datetime.now().isoformat(timespec='seconds')}\n")
    hf.write(f"x_train {X_train.shape}, y_train {y_train.shape}, x_test {X_test.shape}, y_test {y_test.shape}\n")
    hf.write(f"segments per class, train: {seg_train}\nsegments per class, test: {seg_test}\n")
    hf.write(f"md5 of x_train.npy: {md5}\nofficial GatewayNAS.py (no split parameter): confirmed\n")
    hf.write("protocol: batch_size=128, val_split=0.1 (default), epochs=500, lr=0.01, fixed architecture (6,4)\n")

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

    repeat_dir = os.path.join(run_dir, f"cwru_{TAG}_repeat_{rep_num}")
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

print(f"\n\n{'='*70}\n=== Summary: CWRU, variant {TAG}, official code, (k=6,c=4), N={N_REPEATS} repeats ===\n{'='*70}")
for r in results:
    print(f"  Repeat {r['repeat']}: {r['test_accuracy']*100:.2f}%  "
          f"(train {r['train_wallclock_s']/3600:.2f}h, Flash={r['flash_bytes']}, RAM={r['ram_bytes']})")
accs = [r["test_accuracy"] for r in results]
print(f"\nRange: {min(accs)*100:.2f}% to {max(accs)*100:.2f}%  Spread (max-min): {(max(accs)-min(accs))*100:.2f} pp  "
      f"Mean: {statistics.mean(accs)*100:.2f}%  Std: {statistics.stdev(accs)*100:.2f} pp")
print(f"Paper's claimed accuracy for (6,4): {PAPER_CLAIMED_ACCURACY*100:.1f}%")
print("References, same architecture and protocol: own dataset 95.42, 92.92, 86.25, 97.50, 97.92 %; BearingNAS-script dataset (random split) 98.75, 99.75, 99.50, 99.25, 99.25 %")
