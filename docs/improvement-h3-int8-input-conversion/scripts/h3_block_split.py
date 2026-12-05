"""H3, step 3: does the window mean identify the recording over time? No training, analysis of the data only.

Context. In src/prepare_cwru.py every class is one CWRU recording (one .mat file, 0 HP), cut into 119 non-overlapping
windows of 512 samples in time order, then split 80/20 at random per class (seed 42). Train and test windows therefore come
from the same 10 recordings. Step 2 found that two window statistics (mean, standard deviation) give a Gaussian naive Bayes
accuracy of 0.9625 on that split. This script asks what happens when the split follows time instead of chance.

What it does (no model is trained):
  1. Rebuilds the windows with the functions of src/prepare_cwru.py (same files, same resampling, same order).
  2. Reproduces the random split of prepare_cwru.py (seed 42, same loop) and its naive Bayes accuracies, as a check.
     If a saved x_test.npy exists, checks that the rebuilt test windows equal it.
  3. Chronological split (EXTRAPOLATION, the strict test): per class the first 95 windows in time order are the train
     set and the last 24 the test set (same counts as the random split, int(119 * 0.8)). The model sees the past and is
     tested on the future of the same recording. Min-max normalization uses the train windows only, as in
     prepare_cwru.py. Naive Bayes accuracy for: window mean only, window std only, both. Also, per class, the difference
     between the mean level of the test windows and of the train windows, in levels.
  4. Block cross-validation (INTERPOLATION, a separate and more lenient test): the 119 windows of each class are cut into
     5 contiguous blocks; each block is the test set once and the 4 other blocks are the train set. Except for the first
     and the last block, the train windows lie on both sides of the test windows. Do not read this as a test of
     extrapolation to later windows: section 3 is.
  5. Drift: per class, the window mean (in input levels, 1 level = 1/255 of the normalized range of the random split)
     per block, and the slope over time.

Decision rule fixed before the measurement. Accuracy of the naive Bayes on mean and std together, read separately for the
chronological split (strict, decides the question of stability through time) and for the block cross-validation:
  >= 0.85 : the two statistics identify the recording through time; the random-split score is not mainly due to
            neighbouring windows.
  < 0.70  : a large part of the random-split score came from windows close in time (slow drift inside a recording).
  between : mixed result, reported as such.
If the two sections disagree, the chronological one is reported first and the difference is stated.
The check in step 2 is predicted to reproduce (mean only 0.5875, std only 0.6792, both 0.9625) within 0.002.

Run from scripts/ in the gatewaynas environment: python h3_block_split.py
Output: ../results/h3_block_split.json and a text report on screen.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "..", "src"))
OUT = os.path.normpath(os.path.join(HERE, "..", "results"))
NB_FOLDS = 5


def window_features(x):
    flat = x.reshape(len(x), -1).astype(np.float64)
    return flat.mean(1), flat.std(1)


def naive_bayes_accuracy(ftr, ytr, fte, yte):
    classes = np.unique(ytr)
    ll = np.zeros((len(fte), len(classes)))
    for i, c in enumerate(classes):
        f = ftr[ytr == c]
        mu, var = f.mean(0), f.var(0) + 1e-12
        ll[:, i] = (-0.5 * (np.log(2 * np.pi * var) + (fte - mu) ** 2 / var)).sum(1)
    return float(np.mean(classes[np.argmax(ll, 1)] == yte))


def normalize(xtr, xte):
    lo, hi = xtr.min(), xtr.max()
    return (xtr - lo) / (hi - lo), (xte - lo) / (hi - lo), float(lo), float(hi)


def nb_all(xtr, ytr, xte, yte):
    mtr, str_ = window_features(xtr)
    mte, ste = window_features(xte)
    return dict(mean_only=naive_bayes_accuracy(mtr[:, None], ytr, mte[:, None], yte),
                std_only=naive_bayes_accuracy(str_[:, None], ytr, ste[:, None], yte),
                both=naive_bayes_accuracy(np.stack([mtr, str_], 1), ytr, np.stack([mte, ste], 1), yte))


def random_split_indices(y_int, n_classes, train_fraction):
    # same loop and same random generator calls as prepare_cwru.py
    rng = np.random.default_rng(seed=42)
    tr, te = [], []
    for c in range(n_classes):
        idx = np.where(y_int == c)[0]
        rng.shuffle(idx)
        n_train = int(len(idx) * train_fraction)
        tr.extend(idx[:n_train])
        te.extend(idx[n_train:])
    tr, te = np.array(tr), np.array(te)
    rng.shuffle(tr)
    rng.shuffle(te)
    return tr, te


def analyze(X, y_int, n_classes, train_fraction, saved_x_test=None):
    """X: (N, 512) raw windows in time order inside each class; y_int: class index per window."""
    res = {}
    tr, te = random_split_indices(y_int, n_classes, train_fraction)
    xtr, xte, lo, hi = normalize(X[tr], X[te])
    res["random_split"] = dict(n_train=int(len(tr)), n_test=int(len(te)), nb=nb_all(xtr, y_int[tr], xte, y_int[te]))
    if saved_x_test is not None:
        s = saved_x_test.reshape(len(saved_x_test), -1)
        res["random_split"]["matches_saved_x_test"] = bool(s.shape == xte.shape and np.allclose(s, xte, atol=1e-6))
    ref_lo, ref_hi = lo, hi

    pos = {c: np.where(y_int == c)[0] for c in range(n_classes)}      # indices in time order
    ctr = np.concatenate([pos[c][:int(len(pos[c]) * train_fraction)] for c in range(n_classes)])
    cte = np.concatenate([pos[c][int(len(pos[c]) * train_fraction):] for c in range(n_classes)])
    a, b, _, _ = normalize(X[ctr], X[cte])
    mtr, _ = window_features(a)
    mte, _ = window_features(b)
    gap = []
    for c in range(n_classes):
        gap.append(float((mte[y_int[cte] == c].mean() - mtr[y_int[ctr] == c].mean()) * 255))
    res["chronological"] = dict(n_train=int(len(ctr)), n_test=int(len(cte)), nb=nb_all(a, y_int[ctr], b, y_int[cte]),
                                test_minus_train_mean_levels=gap)

    folds = []
    parts = {c: np.array_split(np.arange(len(pos[c])), NB_FOLDS) for c in range(n_classes)}
    for k in range(NB_FOLDS):
        te_i = np.concatenate([pos[c][parts[c][k]] for c in range(n_classes)])
        tr_i = np.concatenate([pos[c][np.concatenate([parts[c][j] for j in range(NB_FOLDS) if j != k])] for c in range(n_classes)])
        a, b, _, _ = normalize(X[tr_i], X[te_i])
        folds.append(dict(fold=k, n_train=int(len(tr_i)), n_test=int(len(te_i)), nb=nb_all(a, y_int[tr_i], b, y_int[te_i])))
    res["block_folds"] = folds
    res["block_mean"] = {m: float(np.mean([f["nb"][m] for f in folds])) for m in ("mean_only", "std_only", "both")}
    res["block_std"] = {m: float(np.std([f["nb"][m] for f in folds])) for m in ("mean_only", "std_only", "both")}

    Xn = (X - ref_lo) / (ref_hi - ref_lo)
    drift = []
    for c in range(n_classes):
        m, s = window_features(Xn[pos[c]])
        per_block = [float(m[p].mean()) for p in parts[c]]
        slope = float(np.polyfit(np.arange(len(m)), m, 1)[0])
        drift.append(dict(cls=c, n=int(len(m)), block_means=per_block, block_means_levels_vs_first=[float((v - per_block[0]) * 255) for v in per_block],
                          slope_levels_per_100_windows=slope * 255 * 100, std_of_window_means_levels=float(m.std() * 255),
                          block_window_std=[float(s[p].mean()) for p in parts[c]]))
    res["drift"] = drift
    return res


def report(res, class_names):
    r = res["random_split"]
    print(f"Random split (check): train {r['n_train']} test {r['n_test']}  naive Bayes mean only {r['nb']['mean_only']:.4f}, "
          f"std only {r['nb']['std_only']:.4f}, both {r['nb']['both']:.4f}  (step 2: 0.5875, 0.6792, 0.9625)")
    if "matches_saved_x_test" in r:
        print(f"  rebuilt test windows equal the saved x_test.npy: {r['matches_saved_x_test']}")
    ch = res["chronological"]
    print(f"\nChronological split (extrapolation): first windows train {ch['n_train']}, last windows test {ch['n_test']}  "
          f"naive Bayes mean only {ch['nb']['mean_only']:.4f}, std only {ch['nb']['std_only']:.4f}, both {ch['nb']['both']:.4f}")
    print("  test minus train mean level per class (levels): " + " ".join(f"{v:+.2f}" for v in ch["test_minus_train_mean_levels"]))
    print(f"\nBlock cross-validation (interpolation, NOT a test of extrapolation), {NB_FOLDS} contiguous blocks per class, each block is the test set once")
    print("fold | n_train n_test | mean only | std only | both")
    for f in res["block_folds"]:
        print(f"  {f['fold']}  | {f['n_train']:6d} {f['n_test']:6d} | {f['nb']['mean_only']:.4f}   | {f['nb']['std_only']:.4f}  | {f['nb']['both']:.4f}")
    bm, bs = res["block_mean"], res["block_std"]
    print(f"mean +- std over folds: mean only {bm['mean_only']:.4f} +- {bs['mean_only']:.4f}, std only {bm['std_only']:.4f} +- {bs['std_only']:.4f}, "
          f"both {bm['both']:.4f} +- {bs['both']:.4f}")
    print("\nDrift of the window mean inside each recording (levels, 1 level = 1/255; block means relative to block 0)")
    print("class | name | blocks 0..4 (levels vs block 0) | slope (levels per 100 windows) | std of window means (levels)")
    for d in res["drift"]:
        bl = " ".join(f"{v:+6.2f}" for v in d["block_means_levels_vs_first"])
        print(f"  {d['cls']}   | {class_names[d['cls']]:14s} | {bl} | {d['slope_levels_per_100_windows']:+7.2f} | {d['std_of_window_means_levels']:.2f}")


def main():
    sys.path.insert(0, SRC)
    import prepare_cwru as pc
    signals = {}
    for name in pc.CLASS_NAMES:
        file_id, fs = pc.RAW_FILES[name]
        sig = pc.load_de_channel(os.path.join(pc.RAW_DIR, f"{file_id}.mat"), file_id)
        signals[name] = pc.downsample_if_needed(sig, fs, pc.TARGET_FS)
    n_seg = min(len(s) // pc.SEGMENT_LEN for s in signals.values())
    segs, labels = [], []
    for i, name in enumerate(pc.CLASS_NAMES):
        segs.append(pc.segment_signal(signals[name], pc.SEGMENT_LEN, n_seg))
        labels.append(np.full(n_seg, i, dtype=np.int64))
    X, y_int = np.concatenate(segs).astype(np.float32), np.concatenate(labels)
    saved = None
    p = os.path.join(pc.OUT_DIR, "x_test.npy")
    if os.path.exists(p):
        saved = np.load(p)
    res = analyze(X, y_int, len(pc.CLASS_NAMES), pc.TRAIN_FRACTION, saved)
    res["segments_per_class"] = int(n_seg)
    res["class_names"] = list(pc.CLASS_NAMES)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "h3_block_split.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"{n_seg} windows per class, {len(pc.CLASS_NAMES)} classes")
    report(res, pc.CLASS_NAMES)


if __name__ == "__main__":
    main()
