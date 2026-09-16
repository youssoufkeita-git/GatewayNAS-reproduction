"""
Step 4 -- Final training and test-set evaluation of the architecture
confirmed by the corrected Policy B search (Step 3 v2): (k=1, c=3).

Replicates the OFFICIAL final-training protocol exactly, read directly from
the real GatewayNAS.py source (train_resulting_architecture_process /
test_tflite_model_process) -- not re-implemented, just called:

  1. train_resulting_architecture(batch_size=16, learning_rate=0.01, epochs=100)
     -- re-reads resulting_architecture.json, trains with split="final" (the
     real final_train/final_validation manifests), saves the best epoch as
     resulting_model.h5, then quantizes it (using the REAL training data as
     the representative dataset, not a synthetic one) to resulting_model.tflite.
     These are the exact figures documented for the baseline: 100 epochs,
     batch_size=16, learning_rate=0.01 (results/VWW_STM32F401RE/README.md).

  2. test_tflite_model(path_to_test_set=<real mini_val directory>) -- runs
     the quantized resulting_model.tflite through the TFLite interpreter on
     a held-out test set (NOT the internal validation split), producing the
     dataset-level classification accuracy directly comparable to the
     baseline's 76.14% for (k=7, c=2).

  3. RAM/Flash occupancy of the ACTUAL deployed resulting_model.tflite (not
     a freshly-requantized copy) via the real stm32tflm binary, for a
     hardware-cost comparison against (k=7, c=2) alongside the accuracy one.

NOT covered here (left as a manual follow-on step, consistent with the
established discipline of not inventing what cannot be verified from this
environment): on-target latency validation via X-CUBE-AI "validation on
target" on a physical NUCLEO board, as was done for the (k=7,c=2) baseline
per results/VWW_STM32F401RE/hardware_results.md. MACC and parameter count
for (k=1,c=3) were already computed during Algorithm 1's feasibility check
in the Step 3 v2 run -- check step3_v2_log.txt for the printed
{'k': 1, 'c': 3, ...} line rather than recomputing them here.
"""
import sys, os, datetime, subprocess, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from GatewayNAS import GatewayNAS

# --- Real, verified constraints (unchanged; not directly used by this step's
# training/testing calls, but required by the constructor) ---
ram_upper_bound = 40960
flash_upper_bound = 131072
MACC_upper_bound = 2740000
peak_power_consumption = 2.8
val_split = 0.3
cache = False
input_shape = (50, 50, 3)
path_to_training_set = '/home/youss/workspace/GatewayNAS/archive/vww_datasets_reconstructed/visual_wake_words_full/maxi_train'
path_to_test_set = '/home/youss/workspace/GatewayNAS/archive/vww_datasets_reconstructed/visual_wake_words_full/mini_val'

run_dir = os.getcwd()
print(f"=== Step 4: final training + test evaluation ===")
print(f"Working directory: {run_dir}")

resulting_json_path = os.path.join(run_dir, "resulting_architecture.json")
if not os.path.isfile(resulting_json_path):
    print(f"ERROR: {resulting_json_path} not found -- run Step 3 v2 first.")
    sys.exit(1)

with open(resulting_json_path) as fp:
    current_arch = fp.read()
print(f"resulting_architecture.json currently contains: {current_arch.strip()}")

EXPECTED_ARCH = {"k": 1, "c": 3}
try:
    arch = json.loads(current_arch)
except json.JSONDecodeError as e:
    print(f"ERROR: resulting_architecture.json is not valid JSON: {e}. Aborting Step 4.")
    sys.exit(1)
if arch != EXPECTED_ARCH:
    print(f"ERROR: unexpected architecture {arch} -- expected {EXPECTED_ARCH} (the valid Step 3 v2")
    print(f"result). Aborting Step 4 rather than training the wrong architecture. If this content")
    print(f"is intentional (e.g. re-running Step 4 for a different confirmed architecture), update")
    print(f"EXPECTED_ARCH at the top of this check and re-run deliberately.")
    sys.exit(1)
print(f"Confirmed: architecture matches the expected Step 3 v2 result {EXPECTED_ARCH}.\n")

# Back up this exact file before train_resulting_architecture can touch anything else in run_dir.
backup_path = os.path.join(run_dir, "resulting_architecture_step3v2_CONFIRMED.json")
with open(backup_path, "w") as fp:
    fp.write(current_arch)
print(f"Backed up to {backup_path}\n")

if not os.path.isdir(path_to_training_set):
    print(f"ERROR: path_to_training_set does not exist: {path_to_training_set}"); sys.exit(1)
if not os.path.isdir(path_to_test_set):
    print(f"ERROR: path_to_test_set does not exist: {path_to_test_set}"); sys.exit(1)

nas = GatewayNAS(
    ram_upper_bound, flash_upper_bound, MACC_upper_bound,
    peak_power_consumption, peak_power_consumption * 100 * 3600, 100 * 3600,  # generous, unused budget for this step
    path_to_images=path_to_training_set,
    val_split=val_split, cache=cache, input_shape=input_shape,
)

# --- Step 4a: full 100-epoch training + quantization, official protocol, unmodified ---
print("=== Training (100 epochs, batch_size=16, learning_rate=0.01, split='final') ===")
train_start = datetime.datetime.now()
nas.train_resulting_architecture(batch_size=16, learning_rate=0.01, epochs=100)
train_end = datetime.datetime.now()
print(f"Training wall-clock: {(train_end - train_start).total_seconds():.1f}s "
      f"({(train_end - train_start).total_seconds()/3600:.2f}h)\n")

for f in ["resulting_model.h5", "resulting_model.tflite"]:
    p = os.path.join(run_dir, f)
    print(f"{f}: {'present' if os.path.isfile(p) else 'MISSING -- investigate'} "
          f"({os.path.getsize(p) if os.path.isfile(p) else 0} bytes)")

# --- Step 4b: official test-set evaluation (dataset-level accuracy, comparable to 76.14%) ---
print("\n=== Test-set evaluation (held-out mini_val, NOT the internal validation split) ===")
test_accuracy = nas.test_tflite_model(path_to_test_set=path_to_test_set)
print(f"\nRESULT: (k=1, c=3) test accuracy = {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"Baseline for comparison: (k=7, c=2) test accuracy = 0.7614 (76.14%)")
print(f"Difference: {(test_accuracy - 0.7614)*100:+.2f} percentage points")

# --- Step 4c: real RAM/Flash occupancy of the ACTUAL deployed resulting_model.tflite ---
print("\n=== RAM/Flash occupancy of the actual deployed resulting_model.tflite (via stm32tflm) ===")
tflite_path = os.path.join(run_dir, "resulting_model.tflite")
if os.path.isfile(tflite_path) and os.path.isfile(os.path.join(run_dir, "stm32tflm")):
    proc = subprocess.Popen(["./stm32tflm", "resulting_model.tflite"], stdout=subprocess.PIPE, cwd=run_dir)
    try:
        outs, errs = proc.communicate(timeout=30)
        print(f"Raw stm32tflm output (for manual verification of the parse below): {outs}")
        nums = re.findall(r'\d+', str(outs))
        print(f"All numbers found in output, in order: {nums}")
        if len(nums) >= 2:
            flash, ram = nums[0], nums[1]
            print(f"Parsed as: Flash={flash} (1st number), RAM={ram} (2nd number) -- this is the")
            print(f"SAME order/regex the official evaluate_flash_and_peak_ram_occupancy already uses")
            print(f"(GatewayNAS.py line ~231), which has already produced every RAM/Flash value seen")
            print(f"in this project's logs so far. Still, visually check 'All numbers found' above")
            print(f"against 'Raw stm32tflm output' to confirm the first two really are Flash and RAM,")
            print(f"not some other figure the binary printed first.")
            print(f"Flash: {flash} bytes, RAM: {ram} bytes")
            print(f"Constraints: Flash <= {flash_upper_bound}, RAM <= {ram_upper_bound}")
            print(f"Within constraints: Flash {'OK' if int(flash) <= flash_upper_bound else 'EXCEEDED'}, "
                  f"RAM {'OK' if int(ram) <= ram_upper_bound else 'EXCEEDED'}")
        else:
            print(f"Could not parse stm32tflm output: {outs}")
    except subprocess.TimeoutExpired:
        proc.kill()
        print("stm32tflm timed out")
else:
    print("resulting_model.tflite or stm32tflm not found -- skipping RAM/Flash check")

print("\n=== NOT covered by this script (manual follow-on) ===")
print("On-target latency validation (X-CUBE-AI 'validation on target' on a physical NUCLEO")
print("board) -- see results/VWW_STM32F401RE/hardware_results.md for how this was done for the")
print("(k=7,c=2) baseline. MACC/params for (k=1,c=3) were already computed during Algorithm 1's")
print("feasibility check in Step 3 v2 -- see step3_v2_log.txt for the printed {'k': 1, 'c': 3, ...} line.")
