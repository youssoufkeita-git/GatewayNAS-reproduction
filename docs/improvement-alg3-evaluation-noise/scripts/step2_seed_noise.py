#!/usr/bin/env python3
"""Step 2 (Alg 3 stability): how large is the seed noise of the GatewayNAS search score, cell by cell?

Own work (Youssouf Keita). The official code is not modified: the search evaluation of one (k,c) is replayed
exactly as in H0 (docs/improvement-h0-search-criterion/scripts/h0_run.py, worker_search): official GatewayNAS
data loading (30% validation, split seed 11), official model(), QAT wrapper, compile_model(), batch 16, lr 1e-3,
3 x fit(epochs=1), score = max val_accuracy over the 3 epochs rounded to 3 decimals.
The only difference with H0: a seed (python, numpy, tensorflow) is fixed AFTER the official datasets are built and
BEFORE the model is built. The split and the shuffling therefore stay exactly those of the official code (seed 11),
and the seed controls the weight initialisation (and any other random op during training). Runs can be repeated
and paired later. Bitwise reproducibility on CPU is not guaranteed. Whether the data order is really identical from
one run to the next is not assumed: a fingerprint of the first 5 training batches (read from a second, separate copy
of the dataset, so that the training data is not touched) is stored with each record and reported by analyze.

Design: 10 cells (Melanoma) x 5 seeds (0 to 4) = 50 evaluations of 3 epochs, about 35 to 45 minutes.
Cells: (7,3) (9,4) (10,4) (12,4) (16,4) (8,3) (8,5) (4,4) (14,5) (11,5). All were evaluated in H0.
They were chosen from the step 1 result (the top of the step 1 ranking plus a few cells of other size), so this
is the region of the grid where the choice matters, not a random sample of the grid.

Quantities (fixed before the run)
  sigma = mean over the 10 cells of the sample std (ddof=1, 5 seeds) of the official score
  gap   = difference between the two best cells, ranked by their 5-seed mean official score
  corr  = mean over the 10 seed pairs of the Spearman correlation of the official score across the 10 cells
Decision rule (from the validated plan, applied as written)
  NEGLIGIBLE   if sigma < gap/2 AND corr >= 0.8
  WORRYING     if sigma > gap/2 OR  corr <  0.5   (go to step 3)
  INTERMEDIATE otherwise (step 3 on the worst dataset only)

Predictions written on 2027-01-01, before any step 2 measurement
  P1  sigma is between 0.007 and 0.016 (centred on the 0.0113 of H0 and 0.0114 of step 1: not independent).
  P2  gap is below 0.006 (the gaps below the best cell in step 1 were 0.0007, 0.0012, 0.0050).
  P3  sigma > gap/2.
  P4  corr < 0.8 (I expect 0.2 to 0.7: the 10 cells are close to each other, so less spread than in step 1).
  P5  at least 3 different cells are the best (unrounded score) in at least one of the 5 seeds.
  Consequence of P1 to P3 together: verdict WORRYING. A prediction that fails is reported as failed.

Usage (from this scripts folder, conda env gatewaynas active)
  python step2_seed_noise.py run                      # 50 evaluations, resumable
  python step2_seed_noise.py analyze | tee ../results/step2_output.txt
  python step2_seed_noise.py run --cells 3:1 --seeds 0 --out /tmp/step2_smoke     # one-evaluation smoke test
"""
import argparse, json, os, random, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
H0_SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "..", "improvement-h0-search-criterion", "scripts"))
sys.path.insert(0, H0_SCRIPTS)
from h0_run import read_cfg, make_official, rank, spearman, SEARCH_SCRIPT, load, append  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results")
CELLS = "7:3,9:4,10:4,12:4,16:4,8:3,8:5,4:4,14:5,11:5"
SEEDS = "0,1,2,3,4"
FILE = "step2_search.jsonl"


def parse_cells(s):
    return [tuple(int(v) for v in x.split(":")) for x in s.split(",")]


def parse_seeds(s):
    return [int(x) for x in s.split(",")]


def worker(a):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    import hashlib
    import tensorflow_model_optimization as tfmot
    cfg = read_cfg(a.search_script)
    g = make_official(cfg)
    t0 = time.time()
    train_ds, val_ds = g.load_training_and_validation_sets(g.search_batch_size, cache=g.cache)
    fp_ds, _ = g.load_training_and_validation_sets(g.search_batch_size, cache=False)   # separate copy, for the fingerprint
    hsh = hashlib.md5()
    for x, y in fp_ds.take(5):
        hsh.update(x.numpy().tobytes()); hsh.update(y.numpy().tobytes())
    order_fp = hsh.hexdigest()[:10]
    random.seed(a.seed); np.random.seed(a.seed); tf.random.set_seed(a.seed)      # after the datasets, before the model
    model = g.model(a.k, a.c)[0]
    params = int(model.count_params())
    model = tfmot.quantization.keras.quantize_model(model)
    g.compile_model(model, g.search_learning_rate)
    ep = []
    for _ in range(g.epochs_to_evaluate):
        h = model.fit(train_ds, epochs=1, validation_data=val_ds, validation_freq=1, verbose=2).history
        ep.append({m: float(h[m][0]) for m in ("loss", "accuracy", "val_loss", "val_accuracy")})
    best = max(e["val_accuracy"] for e in ep)
    score = float(np.around(best, 3))                      # official: max val acc over the epochs, 3 decimals
    append(a.out, FILE, dict(k=a.k, c=a.c, seed=a.seed, params=params, seconds=time.time() - t0,
                             epochs=ep, score=score, score_unrounded=float(best), order_fp=order_fp))
    print(f"SEARCH k={a.k} c={a.c} seed={a.seed} score={score} order_fp={order_fp}")


def run(a):
    cells, seeds = parse_cells(a.cells), parse_seeds(a.seeds)
    done = {(r["k"], r["c"], r["seed"]) for r in load(a.out, FILE)}
    todo = [(s, k, c) for s in seeds for (k, c) in cells if (k, c, s) not in done]
    print(f"{len(todo)} evaluation(s) to do, {len(done)} already done", flush=True)
    t0 = time.time()
    for i, (s, k, c) in enumerate(todo, 1):
        cmd = [sys.executable, os.path.abspath(__file__), "worker", "--k", str(k), "--c", str(c), "--seed", str(s),
               "--out", a.out, "--search-script", a.search_script]
        if subprocess.run(cmd).returncode != 0:
            print(f"FAILED k={k} c={c} seed={s}", flush=True)
        el = time.time() - t0
        print(f"[{i}/{len(todo)}] elapsed {el/60:.1f} min, about {el/i*(len(todo)-i)/60:.1f} min left", flush=True)
    print("done. Next: python step2_seed_noise.py analyze | tee ../results/step2_output.txt")


def pairwise(M):
    """Spearman between the columns of M (cells x seeds), all seed pairs."""
    m = M.shape[1]
    return [spearman(M[:, i], M[:, j]) for i in range(m) for j in range(i + 1, m)]


def analyze(a):
    cells, seeds = parse_cells(a.cells), parse_seeds(a.seeds)
    by = {}
    for r in load(a.out, FILE):
        key = (r["k"], r["c"], r["seed"])
        if key in by:
            print("DUPLICATE record for", key, "- stop, check the file"); return
        by[key] = r
    missing = [(k, c, s) for (k, c) in cells for s in seeds if (k, c, s) not in by]
    if missing:
        print(f"INCOMPLETE: {len(missing)} of {len(cells)*len(seeds)} evaluations missing, e.g. {missing[:5]}"); return
    bad = [key for key, r in by.items() if len(r["epochs"]) != 3]
    if bad:
        print("records without exactly 3 epochs:", bad[:5]); return
    if len(cells) < 3 or len(seeds) < 2:
        print("need at least 3 cells and 2 seeds to analyse"); return
    n, m = len(cells), len(seeds)
    S = np.array([[by[(k, c, s)]["score"] for s in seeds] for (k, c) in cells])
    U = np.array([[by[(k, c, s)]["score_unrounded"] for s in seeds] for (k, c) in cells])
    L = np.array([[min(e["val_loss"] for e in by[(k, c, s)]["epochs"]) for s in seeds] for (k, c) in cells])
    P = [by[(k, c, seeds[0])]["params"] for (k, c) in cells]
    extra = len([1 for key in by if (key[0], key[1]) not in cells or key[2] not in seeds])
    print(f"{n} cells x {m} seeds = {n*m} evaluations read from {os.path.join(a.out, FILE)}"
          + (f" ({extra} other records ignored)" if extra else ""))

    mean, sd = S.mean(1), S.std(1, ddof=1)
    order = np.argsort(-mean, kind="stable")
    print("\nOFFICIAL SCORE (max val acc over 3 epochs, 3 decimals), cells ranked by 5-seed mean")
    print(" rank   k   c   params |   mean    std |    min    max | scores by seed " + str(seeds))
    for r, i in enumerate(order, 1):
        print(f"{r:5d} {cells[i][0]:3d} {cells[i][1]:3d} {P[i]:8d} | {mean[i]:.4f} {sd[i]:.4f} | "
              f"{S[i].min():.3f} {S[i].max():.3f} | " + " ".join(f"{v:.3f}" for v in S[i]))

    sigma = float(sd.mean())
    gap = float(mean[order[0]] - mean[order[1]])
    pair = pairwise(S)
    nan = sum(np.isnan(pair))
    corr = float(np.nanmean(pair)); corr_min = float(np.nanmin(pair))
    print(f"\nsigma (mean per-cell std)          : {sigma:.4f}   (std of the two best cells: "
          f"{sd[order[0]]:.4f}, {sd[order[1]]:.4f})")
    print(f"gap between the two best cells     : {gap:.4f}   half gap = {gap/2:.4f}")
    print(f"corr (mean Spearman between seeds) : {corr:.3f}   min {corr_min:.3f}"
          + (f"   ({nan} pair(s) undefined, ignored)" if nan else ""))

    print("\nBEST CELL IN EACH SEED")
    uw = []
    for j, s in enumerate(seeds):
        top = S[:, j].max()
        tied = [cells[i] for i in range(n) if S[i, j] == top]
        u = cells[int(np.argmax(U[:, j]))]
        uw.append(u)
        print(f"  seed {s}: rounded best {top:.3f} shared by {tied}; unrounded best {u} ({U[:, j].max():.5f})")
    distinct = len(set(uw))
    print(f"  distinct unrounded winners over {m} seeds: {distinct}")

    fps = {by[(k, c, s)].get("order_fp") for (k, c) in cells for s in seeds}
    print(f"\nDATA ORDER FINGERPRINT: {len(fps)} distinct value(s) over {n*m} evaluations "
          + ("(identical order in every run)" if len(fps) == 1 else "(the data order is NOT identical between runs)"))
    print("\nARITHMETIC ONLY (assumes independent seeds, not measured): std of a mean of n evaluations")
    for nn in (1, 3, 5):
        print(f"  n={nn}: {sigma/np.sqrt(nn):.4f}   (half gap {gap/2:.4f})")

    lp = pairwise(L)
    print(f"\nINFORMATION ONLY (not part of the decision): val_loss minimum over 3 epochs, "
          f"mean Spearman between seeds {float(np.nanmean(lp)):.3f}")

    if sigma > gap / 2 or corr < 0.5:
        verdict = "WORRYING"
    elif sigma < gap / 2 and corr >= 0.8:
        verdict = "NEGLIGIBLE"
    else:
        verdict = "INTERMEDIATE"
    print(f"\nVERDICT (rule fixed in the plan): {verdict}")
    print("\nPREDICTIONS")
    print(f"  P1 sigma in [0.007, 0.016]       : {0.007 <= sigma <= 0.016}  ({sigma:.4f})")
    print(f"  P2 gap < 0.006                   : {gap < 0.006}  ({gap:.4f})")
    print(f"  P3 sigma > gap/2                 : {sigma > gap/2}")
    print(f"  P4 corr < 0.8                    : {corr < 0.8}  ({corr:.3f})")
    print(f"  P5 at least 3 distinct winners   : {distinct >= 3}  ({distinct})")
    print("\nLIMITS: one dataset (Melanoma); 10 cells chosen from the step 1 result; 5 seeds per cell "
          "(a std from 5 values is itself uncertain by about 35%, the mean over 10 cells is steadier); "
          "the gap is estimated from 5-seed means and is itself uncertain; seeded runs, whereas the real search "
          "is unseeded; the original search visits cells along a path, not all cells.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze", "worker"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--search-script", default=SEARCH_SCRIPT)
    ap.add_argument("--cells", default=CELLS)
    ap.add_argument("--seeds", default=SEEDS)
    ap.add_argument("--k", type=int); ap.add_argument("--c", type=int); ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    {"run": run, "analyze": analyze, "worker": worker}[a.cmd](a)


if __name__ == "__main__":
    main()
