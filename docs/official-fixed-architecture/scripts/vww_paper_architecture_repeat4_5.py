"""
100% official paper + official repo. No stratified pipeline, no manifests, no
reconstruction of our own: this uses docs/algorithm-audit/scripts/GatewayNAS.py
exactly as cloned from the official AndreaMattiaGaravagno/GatewayNAS repository
-- the same file this project's own audit note documents as "the official,
unmodified file." Its load_images_train_and_val(self, batch_size, cache) has
NO split parameter: it calls tf.keras.utils.image_dataset_from_directory on
self.path_to_images once for the training subset and once for the validation
subset, both drawn from the SAME folder via validation_split=self.val_split,
seed=11 -- this is the official code's own, one-and-only data-loading path.

Deepak's instruction: do not let Algorithm 1-3 search run. Fix the architecture
the PAPER itself found for VWW -- (k=8, c=3), the closest comparable row in
Table IV (L412KBU3 target), 78.3% claimed accuracy -- and train it directly,
repeated N_REPEATS times, to see the result. This isolates one variable: our
own earlier search found a DIFFERENT architecture, (7,2). This script checks
whether training the PAPER's OWN architecture, with the plain official code
and nothing else changed, lands close to the paper's claimed accuracy, and how
much repeat-to-repeat spread there is.

Mechanism: write resulting_architecture.json with the target (k,c) directly
(no search process runs at all), then call the real, unmodified
train_resulting_architecture(16, 0.01, 100) and test_tflite_model -- the
official final-training and test protocol, never re-implemented.

Each repeat's outputs (resulting_model.h5/.tflite, the architecture json, RAM/
Flash via stm32tflm) are saved into its own repeat_N/ subfolder before the next
repeat overwrites the shared files that train_resulting_architecture writes to.
"""
import sys, os, datetime, subprocess, re, json, shutil, inspect
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from GatewayNAS import GatewayNAS

# --- Real, verified VWW search constraints (unchanged throughout this project) ---
ram_upper_bound = 40960
flash_upper_bound = 131072
MACC_upper_bound = 2740000
peak_power_consumption = 2.8
val_split = 0.3
cache = False
input_shape = (50, 50, 3)
path_to_training_set = '/home/youss/workspace/GatewayNAS/archive/vww_datasets_reconstructed/visual_wake_words_full/maxi_train'
path_to_test_set = '/home/youss/workspace/GatewayNAS/archive/vww_datasets_reconstructed/visual_wake_words_full/mini_val'

PAPER_ARCH = {"k": 8, "c": 3}   # paper's own VWW architecture (Table IV, L412KBU3 row)
PAPER_CLAIMED_ACCURACY = 0.783
N_REPEATS = 2   # this run performs REPEATS 4 and 5, completing the series at 5 total (as agreed -- stop here)
REPEAT_OFFSET = 3  # so this run's two repeats are labeled/saved as "4" and "5", not "1" and "2"

run_dir = os.getcwd()
print(f"=== 100% official paper + official repo: VWW, fixed architecture (k=8,c=3), REPEATS 4 and 5 (completing the series at N=5, as agreed) ===")
print(f"No search is run. resulting_architecture.json is written directly to {PAPER_ARCH} before each repeat.")
print(f"Paper's claimed accuracy for this architecture: {PAPER_CLAIMED_ACCURACY*100:.1f}%\n")

if not os.path.isdir(path_to_training_set):
    print(f"ERROR: path_to_training_set does not exist: {path_to_training_set}"); sys.exit(1)
if not os.path.isdir(path_to_test_set):
    print(f"ERROR: path_to_test_set does not exist: {path_to_test_set}"); sys.exit(1)

nas = GatewayNAS(
    ram_upper_bound, flash_upper_bound, MACC_upper_bound,
    peak_power_consumption, peak_power_consumption * 100 * 3600, 100 * 3600,  # generous, unused budget -- no search runs
    path_to_images=path_to_training_set,
    val_split=val_split, cache=cache, input_shape=input_shape,
)

accepts_split = "split" in inspect.signature(nas.load_training_and_validation_sets).parameters
print(f"GatewayNAS.py load_training_and_validation_sets has a split= parameter: {accepts_split}")
if accepts_split:
    print("ERROR: this is NOT the plain official file -- it has a split parameter, which means the")
    print("stratified version is present instead. Per instruction, this run must use the official,")
    print("unmodified GatewayNAS.py (e.g. docs/algorithm-audit/scripts/GatewayNAS.py). Aborting.")
    sys.exit(1)
print("Confirmed: plain official code, single validation_split-based load, no manifests, no stratification.\n")

results = []
for rep in range(N_REPEATS):
    rep_num = rep + 1 + REPEAT_OFFSET
    print(f"\n{'='*70}\n=== Repeat {rep_num} of 5 (final planned repeat of this series) ===\n{'='*70}")

    with open(os.path.join(run_dir, "resulting_architecture.json"), "w") as fp:
        json.dump(PAPER_ARCH, fp)
    print(f"resulting_architecture.json set to {PAPER_ARCH} (no search -- fixed directly)")

    print(f"\n--- Training (100 epochs, batch_size=16, learning_rate=0.01, official image_dataset_from_directory) ---")
    train_start = datetime.datetime.now()
    nas.train_resulting_architecture(batch_size=16, learning_rate=0.01, epochs=100)
    train_end = datetime.datetime.now()
    train_elapsed = (train_end - train_start).total_seconds()
    print(f"Training wall-clock: {train_elapsed:.1f}s ({train_elapsed/3600:.2f}h)")

    print(f"\n--- Test-set evaluation (held-out mini_val) ---")
    test_accuracy = nas.test_tflite_model(path_to_test_set=path_to_test_set)
    print(f"Repeat {rep_num} result: test accuracy = {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

    # Preserve this repeat's outputs before the next repeat overwrites the shared files.
    repeat_dir = os.path.join(run_dir, f"repeat_{rep_num}")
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

print(f"\n\n{'='*70}\n=== Summary: this run (repeat 3) ===\n{'='*70}")
for r in results:
    print(f"  Repeat {r['repeat']}: {r['test_accuracy']*100:.2f}%  "
          f"(train {r['train_wallclock_s']/3600:.2f}h, Flash={r['flash_bytes']}, RAM={r['ram_bytes']})")

print(f"\n{'='*70}\n=== Combined summary: official code, (k=8,c=3), all 5 repeats (final -- series complete) ===\n{'='*70}")
print(f"NOTE: repeats 1, 2 and 3's numbers below are the already-known values from the earlier runs,")
print(f"not re-measured here -- included only so the combined view doesn't need manual copy-pasting.")
all_accs = {
    1: 0.7550564586176945,  # full precision, from the real repeat 1 log
    2: 0.7482317905447325,  # full precision, from the real repeat 2 log
    3: 0.7560491376101254,  # full precision, from the real repeat 3 log
}
for r in results:
    all_accs[r["repeat"]] = r["test_accuracy"]
for rep_n in sorted(all_accs):
    print(f"  Repeat {rep_n}: {all_accs[rep_n]*100:.2f}%")
import statistics
vals = list(all_accs.values())
print(f"\nMean: {statistics.mean(vals)*100:.2f}%  Spread (max-min): {(max(vals)-min(vals))*100:.2f} pp  "
      f"Std: {statistics.stdev(vals)*100:.2f} pp")
print(f"\nPaper's claimed accuracy for (8,3): {PAPER_CLAIMED_ACCURACY*100:.1f}%")

