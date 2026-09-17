"""
Driver script for the Phase-3 evaluation-policy measurement.
Real, verified values from youssoufkeita-git/GatewayNAS-reproduction -- every
value traced to a real file in the repo, none guessed or reused from a
different MCU target. See PROVENANCE at the bottom for where each of the
three architectures came from.

NOTE (added after the pipeline-mismatch discovery): this script's correctness
now depends entirely on which GatewayNAS.py sits alongside it. Placed next to
the real, stratified (manifest-based) GatewayNAS.py -- the version that
actually produced the (k=7,c=2)/76.14% baseline -- measure_architecture (in
measure_noise_decomposition_v5.py) will correctly detect and pass split="nas",
matching what the real search uses. Placed next to the plain, non-stratified
version, it will not use split at all -- and either way it will train on
whatever data self.path_to_images / the manifests actually point to. See
GatewayNAS_Phase3_Final_Result.md, Section 3, for the full story of why this
matters and how it was fixed.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from GatewayNAS import GatewayNAS
from measure_noise_decomposition_v5 import run_full_protocol

# --- Search-space constraints, verbatim from src/search_stratified.py (the script
# that actually produced these confirmed architectures) ---
ram_upper_bound = 40960
flash_upper_bound = 131072
MACC_upper_bound = 2740000
peak_power_consumption = 2.8
time_budget = 60 * 60 * 60 * 6          # 1,296,000 s -- exact value from search_stratified.py;
                                          # not used by run_full_protocol's code path, kept for
                                          # constructor consistency with the real search script.
energy_budget = time_budget * peak_power_consumption
val_split = 0.3
cache = False
input_shape = (50, 50, 3)               # from configs/vww.json
path_to_training_set = '/home/youss/workspace/GatewayNAS/archive/vww_datasets_reconstructed/visual_wake_words_full/maxi_train'  # search_stratified.py:13, path corrected

nas = GatewayNAS(
    ram_upper_bound, flash_upper_bound, MACC_upper_bound,
    peak_power_consumption, energy_budget, time_budget,
    path_to_images=path_to_training_set,
    val_split=val_split, cache=cache, input_shape=input_shape,
)

# --- Three real, previously-confirmed architectures. IMPORTANT: these come from
# NON-IDENTICAL experimental protocols (different epoch counts, stratified vs. not)
# -- see PROVENANCE below. Report results with this caveat, not as a clean, fully
# controlled small/medium/large comparison. ---
ARCHITECTURES = {
    "A_small":  (1, 1),   # results/run3_stratified_epochs3/resulting_architecture.json
    "B_medium": (4, 4),   # results/run4_stratified_epochs50/resulting_architecture.json
    "C_large":  (7, 2),   # models/VWW/resulting_architecture.json -- official documented VWW result
}

PROVENANCE = {
    "A_small":  "results/run3_stratified_epochs3/resulting_architecture.json "
                "(stratified validation split, 3 epochs)",
    "B_medium": "results/run4_stratified_epochs50/resulting_architecture.json "
                "(stratified validation split, 50 epochs)",
    "C_large":  "models/VWW/resulting_architecture.json "
                "(official documented VWW result, full search+train protocol; "
                "reported dataset accuracy 76.5% in results/VWW_STM32F401RE/README.md)",
}

if __name__ == "__main__":
    print("=== Architecture provenance (non-identical experimental conditions) ===")
    for name, src in PROVENANCE.items():
        print(f"  {name} {ARCHITECTURES[name]}: {src}")
    print()
    all_traces, meta = run_full_protocol(nas, ARCHITECTURES)
