#!/usr/bin/env python3
"""Step 3a on CIFAR-10 (Alg 3 stability): how stable and how good is the selected cell, for five scoring rules?
Simulation from stored evaluations. No training, no new measurement on the model.

Own work (Youssouf Keita). Same method as step3a_selection_simulation.py (commit 6ec4635, Melanoma). Inputs:
  results/cifar10/step2_search.jsonl       50 search evaluations (CIFAR-10, 10 cells x 5 seeds, 3 epochs each)
  results/cifar10_ref/h0_train.jsonl       full trainings (paper protocol, float, 100 epochs, official model), 3 per
                                           cell for the 7 cells that a rule based on the official score can select:
                                           (16,4) (15,4) (12,4) (10,4) (14,5) (11,5) (8,5); test accuracy, CIFAR-10 test set
The references were made after, and independently of, the step 2 searches. The three lowest cells of step 2,
(6,3) (4,4) (2,2), have no reference: their best score (0.533) is below the lowest score of (16,4) (0.659), so no rule
based on the official score can select them. The simulation keeps all 10 cells and counts any pick of a cell without
reference (regret is then undefined for that search and the search is left out of the regret statistics).

Simulation. A "search" draws, for each of the 10 cells, one of its 5 observed evaluations (independently across
cells), then selects one cell with a scoring rule. N_DRAWS searches per rule. The 5 observed values of a cell are a
small sample, so the draws are not true repetitions. Ties on the rounded score are broken at random (the official tie
rule has not been verified).

Rules (one difference at a time, against rule 1)
  R1 official score, 1 evaluation per cell (cost 1). Baseline.
  R2 minimum validation loss over the 3 epochs, 1 evaluation per cell (cost 1). Same draws as R1.
  R3 official score, mean of 3 evaluations per cell (3 of the 5, without replacement) (cost 3).
  R4 official score, mean of the 5 evaluations per cell (cost 5). One result, no spread, reported only.
  R5 smallest cell (fewest parameters) among the cells whose R1 score is within SIGMA of the best R1 score (cost 1).
     SIGMA = 0.0220, the value measured in the CIFAR-10 step 2. Same draws as R1.

Measures
  stability : share of searches that select the most frequent cell; number of different cells selected.
  quality   : estimated regret = mean test accuracy of the best referenced cell minus that of the selected cell
              (mean +- std over draws); share of searches with regret above TEST_NOISE; share within TEST_NOISE of the
              best. TEST_NOISE = mean per-cell std of the reference trainings (computed by the script).
  cost      : evaluations per cell; mean parameter count of the selected cell.

Gate for a step 3b on CIFAR-10, fixed before the reference trainings: a rule goes to 3b only if, against R1, it raises the
share of the most frequent cell by at least 0.15 OR lowers the mean regret by at least one standard error of the
reference (TEST_NOISE / sqrt(3)). R4 is reported only and not gated.

Predictions written on 2 January 2027, before the reference trainings (recorded in commit message of the
empty commit "CIFAR-10 step 3a: design and predictions")
  P1 R1: the most frequent cell is selected in less than 60% of the searches.
  P2 R3 raises that share by at least 0.10 compared with R1.
  P3 R2 does not raise that share by more than 0.10 compared with R1 (a drop also satisfies this).
  P4 R1: the mean estimated regret is below 0.02 of test accuracy.
  P5 R5: the mean estimated regret exceeds that of R1 by more than 0.005.

Limits: one dataset (CIFAR-10); 10 cells chosen from a one-seed pilot, not the path of the GatewayNAS algorithm; 5
observed values per cell; the reference is the best of the 7 referenced cells, not of the whole grid, with a noise of
about TEST_NOISE/sqrt(3); tie rule unverified; R5 threshold measured on these same data.

Usage (from this scripts folder, conda env gatewaynas active)
  python step3a_selection_simulation_cifar10.py | tee ../results/cifar10_step3a_output.txt
"""
import argparse, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
STEP2 = os.path.join(RES, "cifar10")
REF = os.path.join(RES, "cifar10_ref", "h0_train.jsonl")
REF_CELLS = [(16, 4), (15, 4), (12, 4), (10, 4), (14, 5), (11, 5), (8, 5)]
SIGMA = 0.0220
N_DRAWS = 20000
RNG_SEED = 20270102


def read(path):
    return [json.loads(l) for l in open(path)]


def summarize(name, cost, sel, cells, P, ref, ref_best, tnoise, show=6):
    n = len(cells)
    freq = np.bincount(sel, minlength=n) / len(sel)
    order = np.argsort(-freq)
    valid = ~np.isnan(ref[sel])
    regret = ref_best - ref[sel][valid]
    r = dict(name=name, modal=float(freq.max()), modal_cell=cells[int(order[0])], distinct=int((freq > 0).sum()),
             reg_mean=float(regret.mean()) if valid.any() else float("nan"),
             reg_std=float(regret.std(ddof=1)) if valid.sum() > 1 else float("nan"),
             reg_gt=float((regret > tnoise).mean()) if valid.any() else float("nan"),
             ok=float((regret <= tnoise).mean()) if valid.any() else float("nan"),
             params=float(P[sel].mean()), cost=cost, unref=int((~valid).sum()), n=len(sel))
    print(f"\n{name}  (cost {cost} evaluation(s) per cell)")
    print("  selected cells: " + ", ".join(f"({cells[i][0]},{cells[i][1]}) {freq[i]:.3f}" for i in order[:show] if freq[i] > 0))
    print(f"  most frequent cell {r['modal_cell']} selected in {r['modal']:.3f} of searches; "
          f"{r['distinct']} different cells selected")
    print(f"  estimated regret (test acc, vs best of the 7 referenced): mean {r['reg_mean']:.4f}  std over draws {r['reg_std']:.4f}; "
          f"share above {tnoise:.4f}: {r['reg_gt']:.3f}; share within that of the best: {r['ok']:.3f}; "
          f"selects the best of the 7: {float((regret == 0).mean()) if valid.any() else float('nan'):.3f}")
    print(f"  picks of a cell without reference: {r['unref']} of {r['n']}" + ("   <-- regret excludes these" if r['unref'] else ""))
    print(f"  mean parameters of the selected cell: {r['params']:.0f}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=STEP2)
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    a = ap.parse_args()

    R = read(os.path.join(a.out, "step2_search.jsonl"))
    cells = sorted({(r["k"], r["c"]) for r in R})
    seeds = sorted({r["seed"] for r in R})
    by = {}
    for r in R:
        key = (r["k"], r["c"], r["seed"])
        if key in by:
            print("DUPLICATE", key); return
        by[key] = r
    miss = [(k, c, s) for (k, c) in cells for s in seeds if (k, c, s) not in by]
    if miss or len(cells) != 10 or len(seeds) != 5:
        print(f"INCOMPLETE step 2 data: {len(cells)} cells, {len(seeds)} seeds, missing {miss[:5]}"); return
    n, m = len(cells), len(seeds)
    S = np.array([[by[(k, c, s)]["score"] for s in seeds] for (k, c) in cells])
    Lm = np.array([[min(e["val_loss"] for e in by[(k, c, s)]["epochs"]) for s in seeds] for (k, c) in cells])
    P = np.array([by[(k, c, seeds[0])]["params"] for (k, c) in cells], float)
    sig = float(S.std(1, ddof=1).mean())
    print(f"{n} cells x {m} seeds from step 2 (sigma measured {sig:.4f}, SIGMA used for R5 {SIGMA})"
          + ("   WARNING: differs from the value fixed before the run" if abs(sig - SIGMA) > 0.0005 else ""))

    T = [r for r in read(a.ref) if r.get("truth_model", "official") == "official"]
    ref = np.full(n, np.nan); ref_sd = np.full(n, np.nan)
    for (k, c) in REF_CELLS:
        i = cells.index((k, c))
        v = [r["test_acc"] for r in T if (r["k"], r["c"]) == (k, c) and r.get("test_acc") is not None]
        if len(v) != 3:
            print(f"reference needs 3 trainings with a test accuracy for cell {(k, c)}, found {len(v)}"); return
        ref[i], ref_sd[i] = np.mean(v), np.std(v, ddof=1)
    ref_best = float(np.nanmax(ref))
    tnoise = float(np.nanmean(ref_sd))
    se = tnoise / np.sqrt(3)
    print("\nREFERENCE (test accuracy of the full training, 3 trainings per cell)")
    print("   k   c   params | test mean   std | step 2 search mean | regret if chosen")
    for i in np.argsort(-np.nan_to_num(ref, nan=-1)):
        if np.isnan(ref[i]):
            continue
        print(f"{cells[i][0]:4d}{cells[i][1]:4d} {int(P[i]):8d} | {ref[i]:.4f}  {ref_sd[i]:.4f} | {S[i].mean():.4f}             | {ref_best - ref[i]:.4f}")
    print("cells without reference: " + ", ".join(str(cells[i]) for i in range(n) if np.isnan(ref[i])))
    print(f"best of the 7 referenced cells: {cells[int(np.nanargmax(ref))]}; TEST_NOISE (mean per-cell std of the "
          f"trainings) = {tnoise:.4f}; standard error of a reference mean = {se:.4f}")

    rng = np.random.default_rng(RNG_SEED)
    N = a.draws
    idx = rng.integers(0, m, (N, n))
    sc = S[np.arange(n), idx]
    lo = Lm[np.arange(n), idx]
    jit = 1e-7 * rng.random((N, n))
    sel1 = np.argmax(sc + jit, axis=1)
    sel2 = np.argmin(lo, axis=1)
    sub = np.argsort(rng.random((N, n, m)), axis=2)[:, :, :3]
    sc3 = np.take_along_axis(np.broadcast_to(S, (N, n, m)), sub, axis=2).mean(axis=2)
    sel3 = np.argmax(sc3 + 1e-8 * rng.random((N, n)), axis=1)
    sel4 = np.full(1, int(np.argmax(S.mean(1))))
    top = sc.max(1, keepdims=True)
    sel5 = np.where(sc >= top - SIGMA, P[None, :], np.inf).argmin(1)
    ties = float(((sc == top).sum(1) > 1).mean())
    print(f"\n{N} simulated searches (seed {RNG_SEED}). R1 draws with a tie at the top of the rounded score: {ties:.3f}")

    args = (cells, P, ref, ref_best, tnoise)
    r1 = summarize("R1 official score, 1 evaluation", 1, sel1, *args)
    r2 = summarize("R2 minimum val loss, 1 evaluation", 1, sel2, *args)
    r3 = summarize("R3 official score, mean of 3 evaluations", 3, sel3, *args)
    r4 = summarize("R4 official score, mean of 5 evaluations (single result)", 5, sel4, *args)
    r5 = summarize(f"R5 smallest cell within {SIGMA} of the best R1 score", 1, sel5, *args)

    print(f"\nGATE FOR STEP 3b (against R1: share of the most frequent cell +0.15, or mean regret -{se:.4f})")
    for r in (r2, r3, r5):
        d_share = r["modal"] - r1["modal"]; d_reg = r1["reg_mean"] - r["reg_mean"]
        passed = d_share >= 0.15 or d_reg >= se
        print(f"  {r['name'][:44]:44s} share {d_share:+.3f}  regret reduction {d_reg:+.4f}  cost {r['cost']}  "
              f"-> {'GOES TO 3b' if passed else 'dropped'}")
    print("  R4 is reported only, not gated: one deterministic result, no spread, so its share of 1.000 says nothing "
          "about stability. It shows where the mean of 5 lands, at cost 5.")

    print("\nPREDICTIONS")
    print(f"  P1 R1 most frequent cell < 0.60          : {r1['modal'] < 0.6}  ({r1['modal']:.3f})")
    print(f"  P2 R3 share at least R1 + 0.10           : {r3['modal'] - r1['modal'] >= 0.10}  ({r3['modal'] - r1['modal']:+.3f})")
    print(f"  P3 R2 gain over R1 not above 0.10        : {r2['modal'] - r1['modal'] <= 0.10}  ({r2['modal'] - r1['modal']:+.3f})")
    print(f"  P4 R1 mean regret < 0.02                 : {r1['reg_mean'] < 0.02}  ({r1['reg_mean']:.4f})")
    print(f"  P5 R5 regret above R1 by more than 0.005 : {r5['reg_mean'] - r1['reg_mean'] > 0.005}  "
          f"(R5 {r5['reg_mean']:.4f}, R1 {r1['reg_mean']:.4f}; params {r5['params']:.0f} vs {r1['params']:.0f})")
    print("\nLIMITS: the reference is the best of the 7 referenced cells, not of the whole grid; regret is an estimate "
          f"(reference standard error about {se:.4f}); one dataset; 10 cells chosen from a one-seed pilot, not the "
          "GatewayNAS path; 5 observed values per cell (draws are not true repetitions); random tie-break, official "
          "tie rule unverified; R5 threshold measured on the same data.")


if __name__ == "__main__":
    main()
