#!/usr/bin/env python3
"""Step 3a (Alg 3 stability): how stable and how good is the selected cell, for several scoring rules?
Simulation from stored evaluations. No training, no new measurement on the model.

Own work (Youssouf Keita). Inputs, both already committed:
  results/step2_search.jsonl   50 search evaluations (Melanoma, 10 cells x 5 seeds, 3 epochs each), step 2
  ../../improvement-h0-search-criterion/results/h0_train.jsonl   H0 full trainings: 3 per cell, test accuracy
The test reference comes from H0 trainings made before and independently of the step 2 searches.
The reference best cell is the best of the 10 studied cells, not necessarily the best cell of the whole grid.

Simulation. A "search" draws, for each of the 10 cells, one of its 5 observed evaluations (independently
across cells), then selects one cell with a scoring rule. N_DRAWS searches per rule. The 5 observed values of a
cell are a small sample, so the draws are not true repetitions: the spread over draws is a simulation spread.
Ties on the rounded score are broken at random (the official tie rule has not been verified).

Rules (one difference at a time, against rule 1)
  R1 official score, 1 evaluation per cell (cost 1). Baseline.
  R2 minimum validation loss over the 3 epochs, 1 evaluation per cell (cost 1). Same draws as R1.
  R3 official score, mean of 3 evaluations per cell (3 of the 5, without replacement) (cost 3).
  R4 official score, mean of the 5 evaluations per cell (cost 5). One result, no spread.
  R5 smallest cell (fewest parameters) among the cells whose R1 score is within SIGMA of the best R1 score
     (cost 1). Same draws as R1. SIGMA = 0.0087, the value measured in step 2. Idea from step 1, to be tested.

Measures
  stability : share of searches that select the most frequent cell; number of different cells selected.
  quality   : estimated regret = mean test accuracy of the best cell among the 10 studied minus that of the selected cell
              (mean +- std over draws), share of searches with regret above 0.005 (test noise between trainings
              of one cell in H0), share of searches that select a cell within 0.005 of the best.
  cost      : evaluations per cell; mean parameter count of the selected cell.

Gate for step 3b (real repeated searches), fixed now: a rule goes to 3b only if, against R1, it raises the
share of the most frequent cell by at least 0.15 OR lowers the mean regret by at least 0.003 (about one standard
error of the reference, 3 trainings). Otherwise it is reported and dropped. Costs are reported beside the gate;
an equal-budget comparison is part of 3b for any rule that costs more than R1. R4 is reported only and is
not gated: it is one deterministic result (no spread), so its share of 1.000 carries no information.

Predictions written on 2 January 2027, before any step 3a result
  P1 R1: the most frequent cell is selected in less than 50% of the searches.
  P2 R3 raises that share compared with R1 but stays below 70%.
  P3 R2 does not raise that share by more than 0.10 compared with R1 (a drop also satisfies this).
  P4 R1: the mean regret is below 0.01 of test accuracy (wrong choices are mostly near-equivalent cells).
     This is the main unknown: I do not know the test accuracies of these 10 cells.
  P5 R5 selects cells with fewer parameters than R1 on average, with a mean regret at most 0.005 above R1.

Limits: one dataset (Melanoma), 10 cells chosen from step 1, not the path of the GatewayNAS algorithm; 5 observed
values per cell; reference noise of about 0.003 (3 trainings); tie rule unverified; rule 5 uses a threshold
measured on these same data.

Usage (from this scripts folder, conda env gatewaynas active)
  python step3a_selection_simulation.py | tee ../results/step3a_output.txt
"""
import argparse, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results")
H0_TRAIN = os.path.normpath(os.path.join(HERE, "..", "..", "improvement-h0-search-criterion", "results", "h0_train.jsonl"))
SIGMA = 0.0087
TEST_NOISE = 0.005
N_DRAWS = 20000
RNG_SEED = 20270102


def read(path):
    return [json.loads(l) for l in open(path)]


def summarize(name, cost, sel, cells, P, ref, ref_best, show=6):
    n = len(cells)
    freq = np.bincount(sel, minlength=n) / len(sel)
    order = np.argsort(-freq)
    regret = ref_best - ref[sel]
    r = dict(name=name, modal=float(freq.max()), modal_cell=cells[int(order[0])], distinct=int((freq > 0).sum()),
             reg_mean=float(regret.mean()), reg_std=float(regret.std(ddof=1)) if len(sel) > 1 else float("nan"),
             reg_gt=float((regret > TEST_NOISE).mean()), ok=float((regret <= TEST_NOISE).mean()),
             params=float(P[sel].mean()), cost=cost)
    print(f"\n{name}  (cost {cost} evaluation(s) per cell)")
    print("  selected cells: " + ", ".join(f"({cells[i][0]},{cells[i][1]}) {freq[i]:.3f}" for i in order[:show] if freq[i] > 0))
    print(f"  most frequent cell {r['modal_cell']} selected in {r['modal']:.3f} of searches; "
          f"{r['distinct']} different cells selected")
    print(f"  estimated regret (test acc, vs best of the 10): mean {r['reg_mean']:.4f}  std over draws {r['reg_std']:.4f}; "
          f"share above {TEST_NOISE}: {r['reg_gt']:.3f}; share within {TEST_NOISE} of the best: {r['ok']:.3f}; "
          f"selects the best of the 10: {float((regret == 0).mean()):.3f}")
    print(f"  mean parameters of the selected cell: {r['params']:.0f}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--h0-train", default=H0_TRAIN)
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

    T = [r for r in read(a.h0_train) if r.get("truth_model", "official") == "official"]
    ref = np.zeros(n); ref_sd = np.zeros(n)
    for i, (k, c) in enumerate(cells):
        v = [r["test_acc"] for r in T if (r["k"], r["c"]) == (k, c) and r.get("test_acc") is not None]
        if len(v) != 3:
            print(f"reference needs 3 trainings with a test accuracy for cell {(k, c)}, found {len(v)}"); return
        ref[i], ref_sd[i] = np.mean(v), np.std(v, ddof=1)
    ref_best = float(ref.max())
    print(f"{n} cells x {m} seeds from step 2; reference = mean test accuracy of 3 H0 trainings per cell")
    print("\nREFERENCE (test accuracy of the full training)")
    print("   k   c   params | test mean   std | regret if chosen | within 0.005 of best")
    for i in np.argsort(-ref):
        print(f"{cells[i][0]:4d}{cells[i][1]:4d} {int(P[i]):8d} | {ref[i]:.4f}  {ref_sd[i]:.4f} | "
              f"{ref_best - ref[i]:.4f}           | {ref_best - ref[i] <= TEST_NOISE}")
    print(f"best cell among the 10 studied (reference): {cells[int(np.argmax(ref))]}; std of the mean of 3 trainings is about "
          f"{float(ref_sd.mean()/np.sqrt(3)):.4f}")

    rng = np.random.default_rng(RNG_SEED)
    N = a.draws
    idx = rng.integers(0, m, (N, n))
    sc = S[np.arange(n), idx]                                   # (N, n) rounded official scores
    lo = Lm[np.arange(n), idx]
    jit = 1e-7 * rng.random((N, n))
    sel1 = np.argmax(sc + jit, axis=1)
    sel2 = np.argmin(lo, axis=1)
    sub = np.argsort(rng.random((N, n, m)), axis=2)[:, :, :3]   # 3 of the 5 evaluations, per cell and draw
    sc3 = np.take_along_axis(np.broadcast_to(S, (N, n, m)), sub, axis=2).mean(axis=2)
    sel3 = np.argmax(sc3 + 1e-8 * rng.random((N, n)), axis=1)
    mean5 = S.mean(1)
    sel4 = np.full(1, int(np.argmax(mean5)))
    top = sc.max(1, keepdims=True)
    elig = sc >= top - SIGMA
    sel5 = np.where(elig, P[None, :], np.inf).argmin(1)
    ties = float(((sc == top).sum(1) > 1).mean())
    print(f"\n{N} simulated searches (seed {RNG_SEED}). R1 draws with a tie at the top of the rounded score: {ties:.3f}")

    r1 = summarize("R1 official score, 1 evaluation", 1, sel1, cells, P, ref, ref_best)
    r2 = summarize("R2 minimum val loss, 1 evaluation", 1, sel2, cells, P, ref, ref_best)
    r3 = summarize("R3 official score, mean of 3 evaluations", 3, sel3, cells, P, ref, ref_best)
    r4 = summarize("R4 official score, mean of 5 evaluations (single result)", 5, sel4, cells, P, ref, ref_best)
    r5 = summarize(f"R5 smallest cell within {SIGMA} of the best R1 score", 1, sel5, cells, P, ref, ref_best)

    print("\nGATE FOR STEP 3b (against R1: share of the most frequent cell +0.15, or mean regret -0.003)")
    for r in (r2, r3, r5):
        d_share = r["modal"] - r1["modal"]; d_reg = r1["reg_mean"] - r["reg_mean"]
        passed = d_share >= 0.15 or d_reg >= 0.003
        print(f"  {r['name'][:44]:44s} share {d_share:+.3f}  regret reduction {d_reg:+.4f}  cost {r['cost']}  "
              f"-> {'GOES TO 3b' if passed else 'dropped'}")
    print("  R4 is reported only, not gated: one deterministic result from the 5 observed evaluations, no spread, "
          "so its share of 1.000 says nothing about stability. It shows where the mean of 5 lands, at cost 5.")

    print("\nPREDICTIONS")
    print(f"  P1 R1 most frequent cell < 0.50          : {r1['modal'] < 0.5}  ({r1['modal']:.3f})")
    print(f"  P2 R3 above R1 and below 0.70            : {r1['modal'] < r3['modal'] < 0.70}  ({r3['modal']:.3f})")
    print(f"  P3 R2 gain over R1 not above 0.10        : {r2['modal'] - r1['modal'] <= 0.10}  ({r2['modal'] - r1['modal']:+.3f})")
    print(f"  P4 R1 mean regret < 0.01                 : {r1['reg_mean'] < 0.01}  ({r1['reg_mean']:.4f})")
    print(f"  P5 R5 fewer params and regret <= R1+0.005: "
          f"{r5['params'] < r1['params'] and r5['reg_mean'] - r1['reg_mean'] <= 0.005}  "
          f"(params {r5['params']:.0f} vs {r1['params']:.0f}; regret {r5['reg_mean']:.4f} vs {r1['reg_mean']:.4f})")
    print("\nLIMITS: the reference is the best of the 10 studied cells, not of the whole grid; regret is an estimate (reference noise about 0.003); one dataset; 10 cells chosen from step 1, not the GatewayNAS path; 5 observed values per cell "
          "(draws are not true repetitions); reference noise about 0.003; random tie-break, official tie rule "
          "unverified; R5 threshold measured on the same data.")


if __name__ == "__main__":
    main()
