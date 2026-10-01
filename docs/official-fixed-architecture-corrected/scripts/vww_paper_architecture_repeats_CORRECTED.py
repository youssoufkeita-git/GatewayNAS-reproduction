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

This script follows a fixed-architecture protocol: Algorithm 1-3 search is not run. The architecture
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

PROTOCOL CORRECTION: this script re-runs the same fixed-architecture check already
done once for this dataset, but with the final-training protocol corrected. The
first run (see the sibling docs/official-fixed-architecture/ folder) mistakenly
used batch_size=16 and a 30% validation split, carried over from the search-phase
convention. The paper's own stated final-training protocol (Section V-D) is
batch_size=128, a 10% validation split, learning rate 1e-2, and 100 epochs (500
for time series, not applicable here). This script uses batch_size=128 and leaves
val_split at the GatewayNAS constructor's own default (0.1 = 10%), matching the
paper's protocol, instead of overriding it to 0.3 as the first run did. Nothing
else changes: same architecture, same official GatewayNAS.py, same data.
"""
import sys, os, datetime, subprocess, re, json, shutil, inspect
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from GatewayNAS import GatewayNAS

# --- Real, verified VWW search constraints (unchanged throughout this project) ---
ram_upper_bound = 40960
flash_upper_bound = 131072
MACC_upper_bound = 2740000
peak_power_consumption = 2.8
cache = False
input_shape = (50, 50, 3)
path_to_training_set = '/home/youss/workspace/GatewayNAS/archive/vww_datasets_reconstructed/visual_wake_words_full/maxi_train'
path_to_test_set = '/home/youss/workspace/GatewayNAS/archive/vww_datasets_reconstructed/visual_wake_words_full/mini_val'

PAPER_ARCH = {"k": 8, "c": 3}   # paper's own VWW architecture (Table IV, L412KBU3 row)
PAPER_CLAIMED_ACCURACY = 0.783
N_REPEATS = 5

run_dir = os.getcwd()
print(f"=== 100% official paper + official repo: VWW, fixed architecture (k=8,c=3), N_REPEATS={N_REPEATS} ===")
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
    # val_split intentionally NOT passed -- uses the constructor's own default, 0.1 (10%),
    # matching the paper's final-training protocol (corrected from the first run's 0.3).
    cache=cache, input_shape=input_shape,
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
    print(f"\n{'='*70}\n=== Repeat {rep+1}/{N_REPEATS} ===\n{'='*70}")

    with open(os.path.join(run_dir, "resulting_architecture.json"), "w") as fp:
        json.dump(PAPER_ARCH, fp)
    print(f"resulting_architecture.json set to {PAPER_ARCH} (no search -- fixed directly)")

    print(f"\n--- Training (100 epochs, batch_size=128, learning_rate=0.01, official image_dataset_from_directory) ---")
    train_start = datetime.datetime.now()
    nas.train_resulting_architecture(batch_size=128, learning_rate=0.01, epochs=100)
    train_end = datetime.datetime.now()
    train_elapsed = (train_end - train_start).total_seconds()
    print(f"Training wall-clock: {train_elapsed:.1f}s ({train_elapsed/3600:.2f}h)")

    print(f"\n--- Test-set evaluation (held-out mini_val) ---")
    test_accuracy = nas.test_tflite_model(path_to_test_set=path_to_test_set)
    print(f"Repeat {rep+1} result: test accuracy = {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

    # Preserve this repeat's outputs before the next repeat overwrites the shared files.
    repeat_dir = os.path.join(run_dir, f"repeat_{rep+1}")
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

    results.append({"repeat": rep+1, "test_accuracy": test_accuracy, "train_wallclock_s": train_elapsed,
                     "flash_bytes": flash, "ram_bytes": ram})
    print(f"Repeat {rep+1} outputs saved to {repeat_dir}/")

print(f"\n\n{'='*70}\n=== Summary: official code, (k=8,c=3), N={N_REPEATS} repeats ===\n{'='*70}")
accs = [r["test_accuracy"] for r in results]
for r in results:
    print(f"  Repeat {r['repeat']}: {r['test_accuracy']*100:.2f}%  "
          f"(train {r['train_wallclock_s']/3600:.2f}h, Flash={r['flash_bytes']}, RAM={r['ram_bytes']})")
if len(accs) > 1:
    import statistics
    print(f"\nMean: {statistics.mean(accs)*100:.2f}%  Spread (max-min): {(max(accs)-min(accs))*100:.2f} pp")
print(f"\nPaper's claimed accuracy for (8,3): {PAPER_CLAIMED_ACCURACY*100:.1f}%")
print(f"\nInterpretation: if these repeats land close to {PAPER_CLAIMED_ACCURACY*100:.1f}%, the earlier gap to the")
print(f"paper was mainly because search finds a different architecture, not a training-protocol issue.")
print(f"If these repeats still fall well short, something else (data, augmentation, or another factor) is at play.")
