"""
H3, step 2: why is the float model so sensitive to a tiny shift of the input on CWRU?  (diagnosis only)

Step 1 (results/analysis.txt) showed that the int8 loss comes from the truncation of the input (a bias of -0.5 level).
A float model shifted by -0.5 level loses 16 points, shifted by +0.5 level it loses nothing, and the loss depends
strongly on the trained model (1.7 to 27 points). This step tests whether the model relies on the mean level
(the DC component) of each window instead of the fault signature. No TFLite conversion here: float models only.

For each of 3 trained models (cell (9,5), seeds 100 + rep, same recipe as h3_int8_diagnosis.py):
  1. accuracy for input shifts from -4 to +4 levels (1 level = 1/255), overall and per class
  2. the window mean (DC) replaced:
       dc_removed     : window mean replaced by the mean of the training window means
       swap_any       : window mean exchanged with that of a random test window (any class), 5 permutations
       swap_same      : window mean exchanged with that of a random test window of the SAME class, 5 permutations
Once (does not depend on the model):
  3. per class: mean, spread and amplitude of the window means and of the window standard deviations (train and test)
  4. accuracy of a Gaussian naive Bayes classifier (train windows -> test windows) that sees only the window mean,
     only the window standard deviation, or both (chance = 0.10)

Every prediction of every model is stored (results file: pred_exact, pred_by_shift, pred_dc_removed, pred_swap_any,
pred_swap_same; the true labels are in the statistics file), so that the windows that change can be identified.

Predictions fixed before the measurement (5 Dec 2026):
  A. The model uses the mean level: accuracy under swap_any falls below 0.80 and stays within 0.02 of the exact-input
     accuracy under swap_same; dc_removed also falls below 0.80; the loss under shifts is concentrated in a few classes.
  B. The model does not use the mean level: swap_any, swap_same and dc_removed all stay within 0.02 of the
     exact-input accuracy. The sensitivity to a shift then has another cause, which this step does not test.
  Windows of the same recording are in both the training and the test set, so a window-mean classifier that does well
  also reflects the identity of the recording (see the seminar discussion of leakage); it does not prove that the
  model uses it. Only the swap controls show what the trained model uses.

Usage (conda env gatewaynas), from this folder:
  python h3_shift_sensitivity.py run --k 9 --c 5 --reps 3
  python h3_shift_sensitivity.py analyze
Smoke test (not kept):
  python h3_shift_sensitivity.py run --k 9 --c 5 --reps 1 --epochs 3 --out ~/h3b_smoke
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEP = os.path.normpath(os.path.join(HERE, "..", "..", "improvement-h0-search-criterion", "scripts"))
sys.path.insert(0, DEP)
from h0_run_cwru import make_g, DATA  # same data and CWRU Run 6 configuration as H0 and H3 step 1

OUT = os.path.normpath(os.path.join(HERE, "..", "results"))
FILE = "h3_shift.jsonl"
STATS = "h3_dc_stats.json"
SHIFTS = [-4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4]    # in levels, 1 level = 1/255
STEP1_FLOAT = [0.9667, 0.9625, 0.9792]                             # float accuracy of the 3 models of step 1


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


def class_stats(x, y):
    m, s = window_features(x)
    rows = []
    for c in range(int(y.max()) + 1):
        k = y == c
        rows.append(dict(cls=c, n=int(k.sum()), mean_of_window_means=float(m[k].mean()), std_of_window_means=float(m[k].std()),
                         mean_window_std=float(s[k].mean()), min=float(x[k].min()), max=float(x[k].max())))
    return rows


def compute_stats(xtr, ytr, xte, yte):
    mtr, str_ = window_features(xtr)
    mte, ste = window_features(xte)
    return dict(train=class_stats(xtr, ytr), test=class_stats(xte, yte),
                nb_dc_only=naive_bayes_accuracy(mtr[:, None], ytr, mte[:, None], yte),
                nb_std_only=naive_bayes_accuracy(str_[:, None], ytr, ste[:, None], yte),
                nb_dc_and_std=naive_bayes_accuracy(np.stack([mtr, str_], 1), ytr, np.stack([mte, ste], 1), yte),
                global_train_window_mean=float(mtr.mean()), test_truth=[int(v) for v in yte])


def per_class(pred, truth):
    return [float(np.mean(pred[truth == c] == c)) if np.any(truth == c) else None for c in range(int(truth.max()) + 1)]


def done_reps(out):
    p = os.path.join(out, FILE)
    return {json.loads(l)["rep"] for l in open(p)} if os.path.exists(p) else set()


def with_window_means(x, new_means):
    """Replace the mean of every window by new_means (one value per window), keeping the shape of x."""
    cur = x.reshape(len(x), -1).mean(1)
    shape = (len(x),) + (1,) * (x.ndim - 1)
    return (x - cur.reshape(shape) + np.asarray(new_means).reshape(shape)).astype(np.float32)


def one_rep(a, g, tf, xt, yt, rep, global_mean):
    seed = 100 + rep
    truth = np.argmax(yt, 1)
    tf.keras.utils.set_random_seed(seed)               # before the data pipeline (shuffling) and the model (initialisation)
    train_ds, val_ds = g.load_training_and_validation_sets(128, cache=g.cache, use_final_split=True)
    model, _, _, params = g.model(a.k, a.c)
    g.compile_model(model, 0.01)
    t0, best, best_ep, best_w = time.time(), 0.0, 0, None
    for e in range(a.epochs):
        h = model.fit(train_ds, epochs=1, validation_data=val_ds, validation_freq=1, verbose=0).history
        v = float(h["val_accuracy"][0])
        if v > best:                                   # strict >, as in the official final training
            best, best_ep, best_w = v, e + 1, model.get_weights()
        if (e + 1) % 50 == 0 or e + 1 == a.epochs:
            print(f"rep={rep} epoch {e+1}/{a.epochs} val_acc={v:.4f} best={best:.4f}", flush=True)
    model.set_weights(best_w)
    xt = xt.astype(np.float32)

    def predict(x):
        return np.argmax(model.predict(x, batch_size=256, verbose=0), 1)

    pred0 = predict(xt)
    rec = dict(k=a.k, c=a.c, rep=rep, seed=seed, params=int(params), epochs=a.epochs, best_val=best, best_epoch=best_ep,
               tf_version=tf.__version__, test_float=float(np.mean(pred0 == truth)), per_class_exact=per_class(pred0, truth),
               pred_exact=pred0.tolist(), shifts=SHIFTS, acc_by_shift=[], per_class_by_shift=[], pred_by_shift=[])
    for s in SHIFTS:
        p = predict(xt + np.float32(s / 255.0))
        rec["acc_by_shift"].append(float(np.mean(p == truth)))
        rec["pred_by_shift"].append(p.tolist())
        rec["per_class_by_shift"].append(per_class(p, truth))
    wm = xt.reshape(len(xt), -1).mean(1)
    p = predict(with_window_means(xt, np.full(len(xt), global_mean)))
    rec["dc_removed"] = float(np.mean(p == truth))
    rec["pred_dc_removed"] = p.tolist()
    rec["dc_removed_per_class"] = per_class(p, truth)
    rng = np.random.default_rng(0)
    any_acc, same_acc, pred_any, pred_same = [], [], [], []
    for _ in range(5):
        pa = predict(with_window_means(xt, wm[rng.permutation(len(xt))]))
        any_acc.append(float(np.mean(pa == truth)))
        pred_any.append(pa.tolist())
        new = wm.copy()
        for c in np.unique(truth):
            idx = np.where(truth == c)[0]
            new[idx] = wm[rng.permutation(idx)]
        ps = predict(with_window_means(xt, new))
        same_acc.append(float(np.mean(ps == truth)))
        pred_same.append(ps.tolist())
    rec["pred_swap_any"], rec["pred_swap_same"] = pred_any, pred_same
    rec["swap_any"], rec["swap_same"] = float(np.mean(any_acc)), float(np.mean(same_acc))
    rec["seconds"] = time.time() - t0
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, FILE), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"REP {rep}: float={rec['test_float']:.4f} | shift -0.5={rec['acc_by_shift'][SHIFTS.index(-0.5)]:.4f} "
          f"+0.5={rec['acc_by_shift'][SHIFTS.index(0.5)]:.4f} | dc_removed={rec['dc_removed']:.4f} "
          f"swap_any={rec['swap_any']:.4f} swap_same={rec['swap_same']:.4f}", flush=True)


def run(a):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    g = make_g(a)
    xtr = np.load(os.path.join(a.data, "x_train.npy"))
    ytr = np.argmax(np.load(os.path.join(a.data, "y_train.npy")), 1)
    xt = np.load(os.path.join(a.data, "x_test.npy"))
    yt = np.load(os.path.join(a.data, "y_test.npy"))
    os.makedirs(a.out, exist_ok=True)
    sp = os.path.join(a.out, STATS)
    if not os.path.exists(sp):
        json.dump(compute_stats(xtr, ytr, xt, np.argmax(yt, 1)), open(sp, "w"))
    global_mean = json.load(open(sp))["global_train_window_mean"]
    for rep in range(a.reps):
        if rep in done_reps(a.out):
            print(f"rep {rep} already done, skipped")
            continue
        one_rep(a, g, tf, xt, yt, rep, global_mean)


def ms(vals):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.4f} +- {v.std(ddof=0):.4f}"


def analyze(a):
    recs = [json.loads(l) for l in open(os.path.join(a.out, FILE))]
    st = json.load(open(os.path.join(a.out, STATS)))
    print(f"{len(recs)} model(s), cell k={recs[0]['k']} c={recs[0]['c']}, epochs={recs[0]['epochs']}, TensorFlow {recs[0]['tf_version']}")
    ref_path = os.path.join(a.out, "h3_diag.jsonl")
    if os.path.exists(ref_path):
        ref = [json.loads(l) for l in open(ref_path)]
        ref_txt = ", ".join(f"{r['test_float']:.4f}" for r in sorted(ref, key=lambda r: r["rep"])) + " (read from h3_diag.jsonl)"
    else:
        ref_txt = ", ".join(str(v) for v in STEP1_FLOAT) + " (constants copied from the step 1 results; h3_diag.jsonl not found)"
    print("float accuracy per model: " + ", ".join(f"{r['test_float']:.4f}" for r in recs) + f"   (step 1: {ref_txt})")
    print("\nshift (levels) | accuracy over models | per model")
    for i, s in enumerate(SHIFTS):
        print(f"{s:+5.1f}          | {ms([r['acc_by_shift'][i] for r in recs])} | "
              + " ".join(f"{r['acc_by_shift'][i]:.4f}" for r in recs))
    truth = np.array(st["test_truth"])
    i = SHIFTS.index(-0.5)
    flips = [set(np.where(np.array(r["pred_by_shift"][i]) != np.array(r["pred_exact"]))[0].tolist()) for r in recs]
    print("\nwindows whose predicted class changes at -0.5 level: " + ", ".join(str(len(f)) for f in flips)
          + f" per model; changed in every model: {len(set.intersection(*flips)) if flips else 0}")
    print("\nwindow mean replaced (accuracy over models | per model):")
    for key in ("dc_removed", "swap_any", "swap_same"):
        print(f"  {key:11s} {ms([r[key] for r in recs])} | " + " ".join(f"{r[key]:.4f}" for r in recs))
    print("\nper-class accuracy, mean over models (exact | -0.5 | +0.5 | -2 | +2 | dc_removed):")
    cols = [("per_class_exact", None), ("per_class_by_shift", -0.5), ("per_class_by_shift", 0.5),
            ("per_class_by_shift", -2), ("per_class_by_shift", 2), ("dc_removed_per_class", None)]
    for c in range(len(st["test"])):
        row = []
        for key, s in cols:
            vals = [(r[key][SHIFTS.index(s)] if s is not None else r[key])[c] for r in recs]
            row.append("  n/a " if any(v is None for v in vals) else f"{np.mean(vals):.3f}")
        print(f"  class {c}: " + " | ".join(row))
    print("\nper class: window mean (mean of window means +- spread), mean window std   [train | test]")
    for tr, te in zip(st["train"], st["test"]):
        print(f"  class {tr['cls']}: {tr['mean_of_window_means']:.4f} +- {tr['std_of_window_means']:.4f}, {tr['mean_window_std']:.4f}"
              f"   |   {te['mean_of_window_means']:.4f} +- {te['std_of_window_means']:.4f}, {te['mean_window_std']:.4f}   (n test {te['n']})")
    print(f"\nGaussian naive Bayes, train windows -> test windows (chance 0.10): window mean only {st['nb_dc_only']:.4f}, "
          f"window std only {st['nb_std_only']:.4f}, both {st['nb_dc_and_std']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--c", type=int, default=5)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=500)
    a = ap.parse_args()
    a.out = os.path.expanduser(a.out)
    {"run": run, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
