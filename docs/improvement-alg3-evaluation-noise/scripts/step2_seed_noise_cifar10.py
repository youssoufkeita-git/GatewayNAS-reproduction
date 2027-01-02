#!/usr/bin/env python3
"""Step 2 on CIFAR-10 (Alg 3 stability): seed noise of the search score, cell by cell.

Own work (Youssouf Keita). Same code as step2_seed_noise.py (commit 4480127), which was used on Melanoma; the only
differences are the defaults (CIFAR-10 config, output folder, cells) and the predictions below. The search
evaluation is replayed exactly as in H0 and step 2: official GatewayNAS data loading (30% validation, split seed
11), official model(), QAT wrapper, compile_model(), batch 16, lr 1e-3, 3 x fit(epochs=1), score = max val_accuracy
over the 3 epochs rounded to 3 decimals. A seed (python, numpy, tensorflow) is fixed after the official datasets
are built and before the model is built, so it controls the weight initialisation. A fingerprint of the first 5
training batches is stored with each record and reported by analyze.

Design: 10 cells x 5 seeds (0 to 4) = 50 evaluations of about 3 minutes each (about 3 hours).
Cells: chosen from the CIFAR-10 pilot (seed 100, 21 cells) by the rule fixed before the pilot (commit a0ee6d9):
the 7 best pilot scores plus the cells ranked 10, 14 and 18. Result of the rule: (16,4) (15,4) (11,5) (14,5)
(10,4) (8,5) (12,4) (6,3) (4,4) (2,2), as printed by cifar10_pilot_select.py.

Quantities and decision rule: identical to the Melanoma step 2.
  sigma = mean over the 10 cells of the sample std (ddof=1, 5 seeds) of the official score
  gap   = difference between the two best cells, ranked by their 5-seed mean official score
  corr  = mean over the 10 seed pairs of the Spearman correlation of the official score across the 10 cells
  NEGLIGIBLE   if sigma < gap/2 AND corr >= 0.8
  WORRYING     if sigma > gap/2 OR  corr <  0.5
  INTERMEDIATE otherwise

Predictions written on 2 January 2027, after the pilot and before any CIFAR-10 step 2 measurement.
Known when writing: the pilot scores, and the cell (15,4) scored 0.672 (seed 0, duration test) and 0.656 (seed 100,
pilot), so P1 is partly informed.
  P1  sigma is between 0.005 and 0.020.
  P2  gap is below 0.010 (the five best pilot scores are within 0.017 of each other).
  P3  sigma > gap/2.
  P4  corr >= 0.7 (unlike Melanoma, the 10 cells span pilot scores from 0.34 to 0.66, so the ranking between
      groups of cells should repeat from seed to seed; on Melanoma corr was 0.090).
  P5  at least 2 different cells are the best (unrounded score) in at least one of the 5 seeds.
  A prediction that fails is reported as failed.

Usage (from this scripts folder, conda env gatewaynas active)
  python step2_seed_noise_cifar10.py run
  python step2_seed_noise_cifar10.py analyze | tee ../results/cifar10_step2_output.txt
"""
import argparse, json, os, random, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
H0_SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "..", "improvement-h0-search-criterion", "scripts"))
sys.path.insert(0, H0_SCRIPTS)
from h0_run import read_cfg, make_official, rank, spearman, load, append  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results", "cifar10")
CIFAR_CONFIG = os.path.join(HERE, "cifar10_search_config.py")
CELLS = "16:4,15:4,11:5,14:5,10:4,8:5,12:4,6:3,4:4,2:2"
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
    print("done. Next: python step2_seed_noise_cifar10.py analyze | tee ../results/cifar10_step2_output.txt")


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
    print(f"  P1 sigma in [0.005, 0.020]       : {0.005 <= sigma <= 0.020}  ({sigma:.4f})")
    print(f"  P2 gap < 0.010                   : {gap < 0.010}  ({gap:.4f})")
    print(f"  P3 sigma > gap/2                 : {sigma > gap/2}")
    print(f"  P4 corr >= 0.7                   : {corr >= 0.7}  ({corr:.3f})")
    print(f"  P5 at least 2 distinct winners   : {distinct >= 2}  ({distinct})")
    print("\nLIMITS: one dataset (CIFAR-10); 10 cells chosen from a one-seed pilot (the winner's curse is avoided by using a different seed, 100);  5 seeds per cell "
          "(a std from 5 values is itself uncertain by about 35%, the mean over 10 cells is steadier); "
          "the gap is estimated from 5-seed means and is itself uncertain; seeded runs, whereas the real search "
          "is unseeded; the original search visits cells along a path, not all cells.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze", "worker"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--search-script", default=CIFAR_CONFIG)
    ap.add_argument("--cells", default=CELLS)
    ap.add_argument("--seeds", default=SEEDS)
    ap.add_argument("--k", type=int); ap.add_argument("--c", type=int); ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    {"run": run, "analyze": analyze, "worker": worker}[a.cmd](a)


if __name__ == "__main__":
    main()
