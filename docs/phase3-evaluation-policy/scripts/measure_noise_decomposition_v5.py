"""
Real-hardware measurement protocol -- v5 (split-aware).

v5 CHANGE FROM THE ORIGINAL v5: measure_architecture now detects whether the
GatewayNAS.py in use is the stratified (manifest-based) version -- which
takes an optional split="nas"/"final" parameter on load_training_and_
validation_sets, defaulting to "final" if omitted -- and explicitly passes
split="nas" when it is. This is the SAME fix, using the SAME detection
technique (inspect.signature, not a bare try/except), already applied to
patch_policy_b_evaluation.py after the pipeline-mismatch discovery: without
it, this script would silently measure noise on the FINAL-TRAINING manifest
(the 115k-image maxi_train set) instead of the actual 10%-subset NAS manifest
(nas_10pct) that Algorithm 3's real search evaluates candidates against --
exactly the bug that invalidated the original Step 2/3 runs before it was
caught. The original N=10 ranking-stability result (A_small/B_medium/C_large)
was produced BEFORE this fix existed, using run_real_experiment.py against a
GatewayNAS.py that, at the time, did not yet support split at all (the plain
non-stratified version) -- so that original result is not itself invalidated
by a wrong split value, but it IS a different, larger dataset (full maxi_train,
115k images) than what the real search actually uses (nas_10pct, ~11.5k
images) for evaluate_architecture_process. This script, run against the
correct stratified GatewayNAS.py, re-measures ranking stability under the
SAME data pipeline the real search uses, to check whether the original
conclusion (between-run noise dominates within-run noise) still holds.

Compares two EVALUATION POLICIES for f(k,c) during search, at identical total
epoch cost per architecture per search step:
  Policy A (official): 1 model, epochs_per_run sequential epochs, f = max.
  Policy B (proposed):  epochs_per_run independent 1-epoch models, f = mean.
Neither changes the deployed model's RAM, Flash, MACC, or latency -- those
depend only on the confirmed (k,c), not on how f(k,c) was estimated during search.
"""
import numpy as np
import time
import inspect
from itertools import combinations

N_RUNS = 10
EPOCHS_PER_RUN = 3


def measure_architecture(nas, k, c, n_runs=N_RUNS, epochs_per_run=EPOCHS_PER_RUN):
    """Collects n_runs independent training traces for one (k, c). Quantization/
    compile sequence is IDENTICAL to evaluate_architecture_process. Passes
    split="nas" if (and only if) this GatewayNAS.py's load_training_and_
    validation_sets supports it (the stratified-reproduction version does;
    the plain official version does not) -- detected once via signature
    inspection, not a bare try/except, so a real error is never swallowed."""
    accepts_split = "split" in inspect.signature(nas.load_training_and_validation_sets).parameters
    print(f"  [{k},{c}] GatewayNAS.py {'supports' if accepts_split else 'does NOT support'} split= "
          f"parameter; {'using split=nas' if accepts_split else 'calling without split (non-stratified version)'}")
    traces = []
    n_models_created = 0
    n_failed = 0
    t_start = time.time()
    for run in range(n_runs):
        try:
            if accepts_split:
                train_ds, validation_ds = nas.load_training_and_validation_sets(nas.search_batch_size, cache=nas.cache, split="nas")
            else:
                train_ds, validation_ds = nas.load_training_and_validation_sets(nas.search_batch_size, cache=nas.cache)
            model = nas.model(k, c)[0]
            n_models_created += 1
            import tensorflow_model_optimization as tfmot
            model = tfmot.quantization.keras.quantize_model(model)
            nas.compile_model(model, nas.search_learning_rate)
            trace = []
            for epoch in range(epochs_per_run):
                hist = model.fit(train_ds, epochs=1, validation_data=validation_ds, validation_freq=1)
                trace.append(hist.history['val_accuracy'][0])
            traces.append(trace)
            print(f"  [{k},{c}] run {run}: {trace}")
        except Exception as e:
            n_failed += 1
            print(f"  [{k},{c}] run {run}: FAILED -- {type(e).__name__}: {e}")
    elapsed = time.time() - t_start
    print(f"  [{k},{c}] done: {len(traces)}/{n_runs} runs succeeded, "
          f"{n_models_created} models created, {n_failed} failures, {elapsed:.1f}s wall-clock")
    return np.array(traces), {"n_models_created": n_models_created, "n_failed": n_failed, "elapsed_s": elapsed}


def descriptive_variance_report(arr, label):
    between_run_var = np.var(arr[:, 0])
    within_run_var = np.mean(np.var(arr, axis=1))
    R = between_run_var / within_run_var if within_run_var > 0 else float('inf')
    print(f"\n--- {label}: descriptive dispersion indicators (NOT a noise decomposition) ---")
    print(f"Dispersion of epoch-1 accuracy across independent runs: {between_run_var:.6f}")
    print(f"Dispersion across the 3 epochs of one run (includes the")
    print(f"  learning-progression trend, not noise alone):         {within_run_var:.6f}")
    print(f"Ratio (descriptive only, not a noise-structure proof):  {R:.2f}")


def policy_report(arr, epochs_per_run=EPOCHS_PER_RUN):
    current_mean = arr.max(axis=1).mean()
    current_std = arr.max(axis=1).std(ddof=1)
    epoch1_mean = arr[:, 0].mean()
    epoch1_std = arr[:, 0].std(ddof=1)
    proposed_std_of_mean = epoch1_std / np.sqrt(epochs_per_run)
    print(f"\n--- Policy A (max, {epochs_per_run} cumulative epochs) vs. "
          f"Policy B (mean, {epochs_per_run} independent 1-epoch runs) ---")
    print(f"Policy A -- mean: {current_mean:.4f}  std: {current_std:.4f}  cost: {epochs_per_run} epochs (1 model)")
    print(f"Policy B -- expected: {epoch1_mean:.4f}  std of the mean: {proposed_std_of_mean:.4f}  "
          f"cost: {epochs_per_run} epochs ({epochs_per_run} models, 1 epoch each)")
    print("Same total epoch cost either way. Policy A's higher raw mean is expected and NOT")
    print("evidence of being 'more accurate' -- max() carries an order-statistic bias, and")
    print("Policy A also benefits from more cumulative learning per sample.")


def rankdata_avg(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x))
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pairwise_classify(values, reference, names):
    pairs = list(combinations(names, 2))
    concordant = discordant = tied = 0
    for a, b in pairs:
        est = np.sign(values[a] - values[b])
        ref = np.sign(reference[a] - reference[b])
        if est == 0 or ref == 0:
            tied += 1
        elif est == ref:
            concordant += 1
        else:
            discordant += 1
    return concordant, discordant, tied, len(pairs)


def spearman_corr_tie_aware(values, reference, names):
    v = np.array([values[n] for n in names])
    r = np.array([reference[n] for n in names])
    rank_v = rankdata_avg(v)
    rank_r = rankdata_avg(r)
    if np.std(rank_v) == 0 or np.std(rank_r) == 0:
        return float('nan')
    return np.corrcoef(rank_v, rank_r)[0, 1]


def ranking_stability_report(all_traces, n_bootstrap=2000, epochs_per_run=EPOCHS_PER_RUN):
    names = list(all_traces.keys())
    reference = {name: all_traces[name][:, -1].mean() for name in names}
    ref_order = sorted(names, key=lambda n: reference[n])

    print(f"\n=== METHODOLOGICAL CAVEAT ===")
    print("The reference ranking and both policies below are computed from the SAME")
    print("collected traces (Policy A's max directly uses the same epoch-3 values that")
    print("define the reference). This is a CONDITIONAL bootstrap stability estimate,")
    print("not an independent validation. Read percentages accordingly.")

    print(f"\n--- Ranking stability across {names} "
          f"(bootstrap, conditional on the {all_traces[names[0]].shape[0]} collected runs per architecture) ---")
    print(f"Epoch-3-based reference ranking: {ref_order}")

    rng = np.random.default_rng(42)
    full_match = {"A": 0, "B": 0}
    concordant_sum = {"A": 0, "B": 0}
    discordant_sum = {"A": 0, "B": 0}
    tied_sum = {"A": 0, "B": 0}
    spearman_sum = {"A": 0.0, "B": 0.0}

    for _ in range(n_bootstrap):
        policy_A_vals, policy_B_vals = {}, {}
        for name in names:
            n_runs = all_traces[name].shape[0]
            one_run_idx = rng.integers(0, n_runs)
            policy_A_vals[name] = all_traces[name][one_run_idx].max()
            indep_idx = rng.integers(0, n_runs, size=epochs_per_run)
            policy_B_vals[name] = all_traces[name][indep_idx, 0].mean()

        order_A = sorted(names, key=lambda n: policy_A_vals[n])
        order_B = sorted(names, key=lambda n: policy_B_vals[n])
        full_match["A"] += int(order_A == ref_order)
        full_match["B"] += int(order_B == ref_order)

        for policy_name, vals in [("A", policy_A_vals), ("B", policy_B_vals)]:
            c, d, t, total = pairwise_classify(vals, reference, names)
            concordant_sum[policy_name] += c
            discordant_sum[policy_name] += d
            tied_sum[policy_name] += t
            spearman_sum[policy_name] += spearman_corr_tie_aware(vals, reference, names)

    total_pairs = len(list(combinations(names, 2))) * n_bootstrap
    print(f"\n{'Metric':45s} {'Policy A (max)':>18s} {'Policy B (mean)':>18s}")
    print(f"{'Full-ranking exact match rate':45s} "
          f"{100*full_match['A']/n_bootstrap:17.1f}% {100*full_match['B']/n_bootstrap:17.1f}%")
    print(f"{'Concordant pairs':45s} {100*concordant_sum['A']/total_pairs:17.1f}% {100*concordant_sum['B']/total_pairs:17.1f}%")
    print(f"{'Discordant pairs (true inversions)':45s} {100*discordant_sum['A']/total_pairs:17.1f}% {100*discordant_sum['B']/total_pairs:17.1f}%")
    print(f"{'Tied pairs (excluded from agreement)':45s} {100*tied_sum['A']/total_pairs:17.1f}% {100*tied_sum['B']/total_pairs:17.1f}%")
    print(f"{'Mean Spearman rank correlation (tie-aware)':45s} "
          f"{spearman_sum['A']/n_bootstrap:18.3f} {spearman_sum['B']/n_bootstrap:18.3f}")


def cost_summary(architectures, meta, n_runs=N_RUNS, epochs_per_run=EPOCHS_PER_RUN):
    print(f"\n--- Cost accounting ---")
    total_models = sum(m["n_models_created"] for m in meta.values())
    total_failed = sum(m["n_failed"] for m in meta.values())
    total_time = sum(m["elapsed_s"] for m in meta.values())
    print(f"Total models created: {total_models}  |  Total failed runs: {total_failed}  |  "
          f"Total wall-clock time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Per-architecture cost PAID BY EACH POLICY during an actual search step is")
    print(f"IDENTICAL: {epochs_per_run} epochs either way. Neither policy changes the deployed")
    print(f"model's RAM, Flash, MACC, or latency -- those depend only on the confirmed (k,c).")


def run_full_protocol(nas, architectures):
    """architectures: dict like {"small": (2,1), "medium": (6,4), "large": (10,6)}"""
    all_traces, meta = {}, {}
    for name, (k, c) in architectures.items():
        print(f"\n=== Measuring architecture '{name}' = (k={k}, c={c}) ===")
        traces, m = measure_architecture(nas, k, c)
        all_traces[name] = traces
        meta[name] = m

    for name in architectures:
        descriptive_variance_report(all_traces[name], label=f"{name} (k={architectures[name][0]}, c={architectures[name][1]})")
        policy_report(all_traces[name])

    ranking_stability_report(all_traces)
    cost_summary(architectures, meta)
    return all_traces, meta
