"""
Independent re-implementation comparison for Finding C.1 (Algorithm 2 off-by-one).
Compares the paper's literal per-item incremental-check pseudocode against a faithful
re-implementation of the official code's widen-then-back-off mechanism, over 5,000
randomized (search-space size, cost, budget) trials, reporting the full distribution
of (paper_count - code_count) -- not just a pass/fail mismatch count.
"""
import random

def paper_algorithm2(search_space_size, t_bar, e_bar, xi_time, xi_energy):
    count = 0
    for _ in range(search_space_size):
        if count * t_bar <= xi_time and count * e_bar <= xi_energy:
            count += 1
        else:
            break
    return count

def code_algorithm2(search_space_size, t_bar_per_epoch, epochs_to_evaluate, energy_per_epoch, xi_time, xi_energy):
    n = 0
    esteemed_time_cost = 0
    esteemed_energy_cost = 0
    while esteemed_energy_cost < xi_energy and esteemed_time_cost < xi_time and n < search_space_size:
        n += 1
        esteemed_time_cost = epochs_to_evaluate * t_bar_per_epoch * n
        esteemed_energy_cost = epochs_to_evaluate * energy_per_epoch * n
    n -= 1
    return n

rng = random.Random(42)  # single fixed seed throughout, for exact reproducibility
N_TRIALS = 5000
diffs = {}
for trial in range(N_TRIALS):
    size = rng.randint(1, 200)
    t_per_epoch = rng.uniform(0.5, 20.0)
    epochs_to_evaluate = 3
    peak_power = rng.uniform(1.0, 6.0)
    t_bar_full = epochs_to_evaluate * t_per_epoch
    energy_per_epoch = peak_power * t_per_epoch
    e_bar_full = epochs_to_evaluate * energy_per_epoch

    xi_time = rng.uniform(0, t_bar_full * size * 1.5)
    xi_energy = rng.uniform(0, e_bar_full * size * 1.5)

    paper_n = paper_algorithm2(size, t_bar_full, e_bar_full, xi_time, xi_energy)
    code_n = code_algorithm2(size, t_per_epoch, epochs_to_evaluate, energy_per_epoch, xi_time, xi_energy)

    d = paper_n - code_n
    diffs[d] = diffs.get(d, 0) + 1

print(f"Trials: {N_TRIALS}  (fixed seed=42, fully reproducible)")
print("Distribution of (paper_formula_count - code_count):")
for d in sorted(diffs):
    print(f"  diff = {d:+d} : {diffs[d]} trials  ({100*diffs[d]/N_TRIALS:.2f}%)")
