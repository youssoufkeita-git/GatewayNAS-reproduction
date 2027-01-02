#!/usr/bin/env python3
"""CIFAR-10 replication: read the pilot and apply the cell-selection rule fixed before the pilot.

Own work (Youssouf Keita). No training. Reads results/cifar10_pilot/step2_search.jsonl written by
step2_seed_noise.py (21 cells, seed 100, official 3-epoch evaluation).

Rule fixed before the pilot (commit a0ee6d9): the 10 cells of the CIFAR-10 step 2 are the 7 best pilot scores
plus the cells ranked 10, 14 and 18 by pilot score. Ranking: higher official score first; ties broken by fewer
parameters.
Predictions fixed before the pilot: P1 Spearman between pilot score and parameter count >= 0.8.
P2 at least 3 cells within 0.02 of the best pilot score.

Usage (from this scripts folder): python cifar10_pilot_select.py | tee ../results/cifar10_pilot_output.txt
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "improvement-h0-search-criterion", "scripts")))
from h0_run import spearman  # noqa: E402

CELLS = "1:0,2:2,3:1,3:3,4:2,4:4,5:2,6:3,6:5,7:3,8:3,8:5,9:3,9:4,10:4,11:5,12:4,14:5,16:4,2:1,15:4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "results", "cifar10_pilot"))
    a = ap.parse_args()
    want = [tuple(int(v) for v in x.split(":")) for x in CELLS.split(",")]
    R = {}
    for line in open(os.path.join(a.out, "step2_search.jsonl")):
        r = json.loads(line)
        key = (r["k"], r["c"])
        if r["seed"] != 100 or len(r["epochs"]) != 3:
            print("unexpected record", key, r["seed"]); return
        if key in R:
            print("DUPLICATE", key); return
        R[key] = r
    miss = [c for c in want if c not in R]
    if miss:
        print(f"INCOMPLETE: {len(miss)} of {len(want)} cells missing: {miss}"); return
    rows = sorted(want, key=lambda c: (-R[c]["score"], R[c]["params"]))
    print("PILOT RANKING (official score, seed 100)")
    print(" rank   k   c   params |  score")
    for i, c in enumerate(rows, 1):
        print(f"{i:5d} {c[0]:3d} {c[1]:3d} {R[c]['params']:8d} | {R[c]['score']:.3f}")
    sc = np.array([R[c]["score"] for c in rows]); pa = np.array([R[c]["params"] for c in rows], float)
    rho = spearman(sc, pa)
    near = int((sc >= sc.max() - 0.02).sum())
    print(f"\nSpearman(score, params) = {rho:.3f}   cells within 0.02 of the best = {near}")
    chosen = [rows[i - 1] for i in (1, 2, 3, 4, 5, 6, 7, 10, 14, 18)]
    print("\nCELLS OF THE CIFAR-10 STEP 2 (ranks 1 to 7, 10, 14, 18):")
    print("  " + ", ".join(f"({k},{c})" for k, c in chosen))
    print("  --cells " + ",".join(f"{k}:{c}" for k, c in chosen))
    print("\nPREDICTIONS")
    print(f"  P1 Spearman(score, params) >= 0.8      : {rho >= 0.8}  ({rho:.3f})")
    print(f"  P2 at least 3 cells within 0.02 of best: {near >= 3}  ({near})")


if __name__ == "__main__":
    main()
