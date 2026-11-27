#!/usr/bin/env python3
"""H2 on CWRU: does a patience in the GatewayNAS greedy search change the architecture it selects?

Own work (Youssouf Keita). Second dataset for H2 (first: Melanoma, tag h2-pass1). Same method and same decision
rules as h2_run.py (not modified); only the data, the worker and the search space change. The official file,
h0_run.py, h0_run_cwru.py and h2_run.py are never modified.

Rule of the official search (GatewayNAS_official_copy.py, search_process):
  - for a given k, every c of the search space is evaluated (no early stop on c);
  - a value of k that does not beat the global best score (strict ">", score rounded to 3 decimals) is a failure;
  - after the first failure, gamma = 1 for good: the search stops doubling k and only refines the step.
H2 (own idea): patience P = number of failed doubling rounds tolerated before switching to refinement.
P = 0 is exactly the official search. P = 1 tries one more doubling after the first failure.

Protocol fixed before any measurement (same as Melanoma): P = 1 is the main hypothesis, P = 2 is a sensitivity
analysis. P is never chosen by looking at the accuracy on the test set, which is only used afterwards to judge the
selected cells. Search score = official score of the CWRU Run 6 configuration (max validation accuracy over 50
epochs, QAT, batch 16, lr 1e-3, stratified 30% validation).

Step 1  space     : search space of the real CWRU constraints, taken from the CWRU search script.
Step 2  table     : evaluate every cell (k,c) several times with the exact search evaluation (h0_run_cwru.py worker-search).
Step 3  simulate  : replay the official rule and the patience variants on paired simulated worlds (one measured score per
                    cell per world, shared by all variants). Reports the distribution of the selected cell, the number of
                    evaluations, the simulated search time and, when final-training results exist (h0_train.jsonl),
                    the expected final accuracy (test float, test int8 with the official truncating conversion,
                    and mean validation accuracy of the last 10 epochs).

Usage (from the scripts folder; --search-script is the CWRU search script that defines the hardware constraints):
  python h2_run_cwru.py space --search-script PATH
  python h2_run_cwru.py table --reps 5
  python h2_run_cwru.py simulate --reps 5
"""
import argparse, json, os, re, subprocess, sys
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from h0_run_cwru import load  # read-only reuse of the CWRU H0 helper

DATA = os.path.expanduser("~/workspace/GatewayNAS/active/datasets/CWRU")
OUT = os.path.join(os.path.dirname(HERE), "results", "h2_cwru")
WORKER = os.path.join(HERE, "h0_run_cwru.py")
TRUTHS = (("test float", "test_float"), ("test int8 trunc", "test_int8_trunc"), ("val last10", "val_last10"))


def read_constraints(path):
    """Read the hardware constraints from the search script (text only, no execution of the search)."""
    txt = open(path).read()
    ctx = {}
    for name in ("ram_upper_bound", "flash_upper_bound", "MACC_upper_bound", "peak_power_consumption",
                 "time_budget", "energy_budget"):
        m = re.findall(rf"^{name}\s*=\s*([^#\n]+)", txt, re.M)
        if not m:
            sys.exit(f"{name} not found in {path}")
        ctx[name] = eval(m[-1].strip(), {"__builtins__": {}}, dict(ctx))
    return ctx


def space(a):
    if not a.search_script:
        sys.exit("--search-script is required for 'space'")
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    cn = read_constraints(a.search_script)
    from GatewayNAS_cwru_run6_config import GatewayNAS
    x = np.load(os.path.join(a.data, "x_train.npy"))
    y = np.load(os.path.join(a.data, "y_train.npy"))
    g = GatewayNAS(cn["ram_upper_bound"], cn["flash_upper_bound"], cn["MACC_upper_bound"],
                   cn["peak_power_consumption"], cn["energy_budget"], cn["time_budget"],
                   x=x, y=y, val_split=0.1, cache=True)
    g.limit_search_space_according_gateway_resources()
    cells = sorted((int(k), int(c)) for k, c in g.search_space)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"cells": cells, "constraints": cn}, open(os.path.join(a.out, "search_space.json"), "w"))
    ks = sorted({k for k, _ in cells})
    print(f"constraints: {cn}")
    print(f"search space: {len(cells)} cells, k from {ks[0]} to {ks[-1]}")
    for k in ks:
        cs = [c for kk, c in cells if kk == k]
        print(f"  k={k:3d}: c in {cs}")


def load_space(a):
    p = os.path.join(a.out, "search_space.json")
    if not os.path.exists(p):
        sys.exit(f"{p} not found: run 'python h2_run_cwru.py space' first")
    return [tuple(c) for c in json.load(open(p))["cells"]]


def table(a):
    cells = load_space(a)
    if a.max_cells:
        cells = cells[:a.max_cells]
    done = {(r["k"], r["c"], r["rep"]) for r in load(a.out, "h0_search.jsonl")}
    todo = sum(1 for rep in range(a.reps) for k, c in cells if (k, c, rep) not in done)
    print(f"{len(cells)} cells x {a.reps} reps, {todo} evaluations to do", flush=True)
    for rep in range(a.reps):
        for k, c in cells:
            if (k, c, rep) in done:
                continue
            cmd = [sys.executable, WORKER, "worker-search", "--k", str(k), "--c", str(c), "--rep", str(rep),
                   "--out", a.out, "--data", a.data]
            if subprocess.run(cmd).returncode != 0:
                print(f"FAILED worker-search k={k} c={c} rep={rep}", flush=True)


def search(space_set, ev, patience):
    """Official search_process with an optional patience. Returns (selected cell, number of evaluations)."""
    k = 1
    beta, gamma = 0, 0
    _k = 1
    best, best_kc = -1.0, None
    n_eval, left = 0, patience
    while 0 < int(np.floor(2.0 ** -beta * k)):
        _c = 0
        improved = False
        while (_k, _c) in space_set:
            s = ev(_k, _c)
            n_eval += 1
            if s > best:
                best, best_kc, improved = s, (_k, _c), True
            _c += 1
        if improved:
            k = best_kc[0]
        else:
            if gamma == 0 and left > 0:
                left -= 1
                _k = 2 * _k          # one more doubling before giving up the expansion phase
                continue
            gamma = 1
        beta += gamma
        _k = k + int(np.floor(2.0 ** -beta * k))
    return best_kc, n_eval


def cell_scores(a):
    S = [r for r in load(a.out, "h0_search.jsonl") if r["rep"] < a.reps]
    d, sec = {}, {}
    for r in sorted(S, key=lambda r: r["rep"]):
        d.setdefault((r["k"], r["c"]), []).append(r["score"])
        sec.setdefault((r["k"], r["c"]), []).append(r["seconds"])
    return d, {key: float(np.mean(v)) for key, v in sec.items()}


def truth_tables(a):
    T = load(a.out, "h0_train.jsonl")
    tabs = {name: {} for name, _ in TRUTHS}
    ntr = {}
    for r in T:
        key = (r["k"], r["c"])
        ntr[key] = ntr.get(key, 0) + 1
        for name, field in TRUTHS:
            if r.get(field) is not None:
                tabs[name].setdefault(key, []).append(r[field])
    return {m: {key: float(np.mean(v)) for key, v in d.items()} for m, d in tabs.items()}, ntr


def simulate(a):
    cells = load_space(a)
    sc, sec = cell_scores(a)
    missing = [c for c in cells if len(sc.get(c, [])) < a.reps]
    if missing:
        sys.exit(f"{len(missing)} cells have fewer than {a.reps} evaluations (first: {missing[:5]}): "
                 f"run 'python h2_run_cwru.py table --reps {a.reps}' first")
    space_set = set(cells)
    rng = np.random.default_rng(a.seed)
    truth, ntrain = truth_tables(a)
    cn = json.load(open(os.path.join(a.out, "search_space.json")))["constraints"]
    tmain = truth[TRUTHS[0][0]]

    print(f"search space: {len(cells)} cells; exactly {a.reps} evaluations per cell")
    sds = [np.std(sc[c], ddof=1) for c in cells]
    print(f"noise of the search score between repeats of the same cell: mean std = {np.mean(sds):.4f}, "
          f"max {np.max(sds):.4f}")
    print(f"time budget of the search script: {cn['time_budget']} s (not binding if the simulated search is shorter)")
    print(f"\nsimulated worlds: {a.sims} (each world is shared by all variants, paired comparison)")
    chosen = {p: [] for p in a.patiences}
    nev = {p: [] for p in a.patiences}
    secs = {p: [] for p in a.patiences}
    for _ in range(a.sims):
        world = {c: sc[c][int(rng.integers(a.reps))] for c in cells}
        for p in a.patiences:
            acc = [0.0]

            def ev(k, c):
                acc[0] += sec[(k, c)]
                return world[(k, c)]
            cell, n = search(space_set, ev, p)
            chosen[p].append(cell)
            nev[p].append(n)
            secs[p].append(acc[0])
    for p in a.patiences:
        ch = Counter(chosen[p])
        tot = a.sims
        print(f"\n=== patience {p}{' (official search)' if p == 0 else ''} ===")
        print(f"mean evaluations: {np.mean(nev[p]):.1f} (min {min(nev[p])}, max {max(nev[p])}); "
              f"mean simulated search time: {np.mean(secs[p]) / 60:.1f} min")
        print("selected cell : probability | mean search score | final test float acc (n trainings)")
        for cell, n in ch.most_common(a.top):
            t = f"{tmain[cell]:.4f} ({ntrain.get(cell, 0)})" if cell in tmain else "not trained"
            print(f"  (k={cell[0]:2d}, c={cell[1]})   {n / tot:6.3f} | {np.mean(sc[cell]):.3f} | {t}")
        for name, _ in TRUTHS:
            tab = truth[name]
            known = [tab[x] for x in chosen[p] if x in tab]
            if known:
                print(f"expected final accuracy ({name}) of the selected cell: {np.mean(known):.4f} "
                      f"(worlds with a known truth: {len(known) / tot:.2f})")
    if 0 in chosen:
        for p in a.patiences:
            if p == 0:
                continue
            same = np.mean([x == y for x, y in zip(chosen[0], chosen[p])])
            print(f"\n--- paired comparison, patience {p} against official ---")
            print(f"probability that the selected cell is the same: {same:.3f}")
            for name, _ in TRUTHS:
                tab = truth[name]
                d = [tab[y] - tab[x] for x, y in zip(chosen[0], chosen[p]) if x in tab and y in tab]
                if d:
                    print(f"final accuracy ({name}), patience {p} minus official, paired: mean {np.mean(d):+.4f}, "
                          f"std {np.std(d):.4f}, share of worlds with a gain {np.mean([v > 0 for v in d]):.3f}, "
                          f"share with a loss {np.mean([v < 0 for v in d]):.3f} (worlds with both truths known: "
                          f"{len(d) / a.sims:.2f})")
    need = sorted({cell for p in a.patiences for cell, n in Counter(chosen[p]).items()
                   if n / a.sims >= a.min_prob and cell not in tmain})
    if need:
        arg = ",".join(f"{k}:{c}" for k, c in need)
        print(f"\ncells selected with probability >= {a.min_prob} and without final training: {len(need)}")
        print("train them with (h0_run_cwru.py, same protocol as the CWRU H0 run, 3 trainings each):")
        print(f"  python h0_run_cwru.py run --candidates {arg} --search-reps 0 --train-reps 3 --out {a.out}")
    rows = ["patience,k,c,probability"]
    for p in a.patiences:
        for cell, n in sorted(Counter(chosen[p]).items()):
            rows.append(f"{p},{cell[0]},{cell[1]},{n / a.sims:.4f}")
    open(os.path.join(a.out, "h2_selection_probabilities.csv"), "w").write("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["space", "table", "simulate"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--search-script", default=None)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--patiences", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--min-prob", type=float, default=0.02)
    a = ap.parse_args()
    {"space": space, "table": table, "simulate": simulate}[a.cmd](a)


if __name__ == "__main__":
    main()
