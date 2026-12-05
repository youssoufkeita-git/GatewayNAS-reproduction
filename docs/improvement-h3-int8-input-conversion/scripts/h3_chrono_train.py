"""H3, step 4: does the float network lose accuracy when the test windows are the LAST windows of each recording?

Context. Step 3 (README_STEP3.md) showed that a Gaussian naive Bayes on two window statistics (mean, standard deviation)
scores 0.9625 on the random split of src/prepare_cwru.py and 0.8917 on a chronological split (first 95 windows of each
class in train, last 24 in test). This step asks whether the network behaves like the naive Bayes.

ONE change compared with steps 1 and 2: the train/test split. Everything else is the same as h3_shift_sensitivity.py:
cell (9, 5), float model, 500 epochs, batch 128, lr 1e-2, best validation epoch (strict >), seeds 100, 101, 102, same
make_g (CWRU Run 6 configuration), min-max normalization from the train windows only (here the chronological train
windows), no clipping of the test windows. The model is evaluated in float only (no int8 conversion).

Chronological data: `build` writes x_train.npy, y_train.npy, x_test.npy, y_test.npy in a folder outside the repository
(datasets are not committed) with the functions of src/prepare_cwru.py, then `run` trains. The validation windows are still
drawn by make_g from the train windows, as in steps 1 and 2 (not changed, see Limits in the README).

Predictions fixed before the measurement. Reference: float accuracy on the random split, 0.9667, 0.9625, 0.9792
(mean 0.9694, standard deviation between models 0.0071; step 1). Mean float accuracy of the 3 models on the chronological
test set:
  P1 : <= 0.92   the network is as sensitive to the position in time as the naive Bayes (drop of at least 5 points, about
                 three times the spread between models).
  P2 : >= 0.95   the network is not (drop under 2 points).
  between 0.92 and 0.95 : mixed result, reported as such.
  P3 : if P1 holds, the classes with the largest |test minus train mean level| in step 3 (classes 6, 2 and 8: +0.53, -0.25,
       -0.19 levels) hold more than half of the errors.
No other result is read as support of P1 or P2.

Run from scripts/ in the gatewaynas environment:
  python h3_chrono_train.py build
  python h3_chrono_train.py run --reps 3
  python h3_chrono_train.py analyze
The paths of src/prepare_cwru.py are relative: `build` must be launched from ~/workspace/GatewayNAS/active/datasets/CWRU
(use the absolute path of this script).
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEP = os.path.normpath(os.path.join(HERE, "..", "..", "improvement-h0-search-criterion", "scripts"))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "..", "src"))
sys.path.insert(0, DEP)
from h0_run_cwru import make_g, DATA  # same data and CWRU Run 6 configuration as H0 and H3 steps 1 and 2

OUT = os.path.normpath(os.path.join(HERE, "..", "results"))
CHRONO_DIR = os.path.expanduser("~/workspace/GatewayNAS/active/datasets/CWRU_chrono")
FILE = "h3_chrono.jsonl"
MANIFEST = "h3_chrono_manifest.json"
STEP3 = "h3_block_split.json"
LATE_CLASSES = [6, 2, 8]           # largest |test minus train mean level| in step 3, fixed before the measurement


def chrono_split_indices(y_int, n_classes, train_fraction):
    """Per class, the first int(n * fraction) windows in time order are train, the rest are test. Then shuffled as in
    prepare_cwru.py (same generator, seed 42), so that only the choice of the windows changes."""
    rng = np.random.default_rng(seed=42)
    tr, te = [], []
    for c in range(n_classes):
        idx = np.where(y_int == c)[0]                  # time order, not shuffled
        n_train = int(len(idx) * train_fraction)
        tr.extend(idx[:n_train])
        te.extend(idx[n_train:])
    tr, te = np.array(tr), np.array(te)
    rng.shuffle(tr)
    rng.shuffle(te)
    return tr, te


def build(a):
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
    X = np.concatenate(segs)[:, np.newaxis, :, np.newaxis].astype(np.float32)   # same shape as prepare_cwru.py
    y_int = np.concatenate(labels)
    n_classes = len(pc.CLASS_NAMES)
    y = np.zeros((len(y_int), n_classes), dtype=np.float32)
    y[np.arange(len(y_int)), y_int] = 1.0
    tr, te = chrono_split_indices(y_int, n_classes, pc.TRAIN_FRACTION)
    xtr, ytr, xte, yte = X[tr], y[tr], X[te], y[te]
    lo, hi = float(xtr.min()), float(xtr.max())
    xtr = (xtr - lo) / (hi - lo)
    xte = (xte - lo) / (hi - lo)                        # not clipped, as in prepare_cwru.py
    # check against the saved random-split data: same shapes, same counts per class
    ref = os.path.join(pc.OUT_DIR, "x_train.npy")
    if os.path.exists(ref):
        r = np.load(ref)
        print(f"reference random-split x_train shape {r.shape}, chronological {xtr.shape}")
        assert r.shape == xtr.shape
    assert np.all(np.bincount(np.argmax(ytr, 1), minlength=n_classes) == int(n_seg * pc.TRAIN_FRACTION))
    os.makedirs(a.data, exist_ok=True)
    for n, v in (("x_train", xtr), ("y_train", ytr), ("x_test", xte), ("y_test", yte)):
        np.save(os.path.join(a.data, n + ".npy"), v)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(windows_per_class=int(n_seg), n_train=int(len(tr)), n_test=int(len(te)), train_min=lo, train_max=hi,
                   test_min=float(xte.min()), test_max=float(xte.max()), train_fraction=pc.TRAIN_FRACTION,
                   train_per_class=int(n_seg * pc.TRAIN_FRACTION), class_names=list(pc.CLASS_NAMES)),
              open(os.path.join(a.out, MANIFEST), "w"), indent=1)
    print(f"{n_seg} windows per class; train {xtr.shape} test {xte.shape}; train range [{lo:.6f}, {hi:.6f}]; "
          f"test range after normalization [{xte.min():.4f}, {xte.max():.4f}]; written to {a.data}")


def per_class(pred, truth):
    return [float(np.mean(pred[truth == c] == c)) if np.any(truth == c) else None for c in range(int(truth.max()) + 1)]


def done_reps(out):
    p = os.path.join(out, FILE)
    return {json.loads(l)["rep"] for l in open(p)} if os.path.exists(p) else set()


def one_rep(a, g, tf, xtr, ytr, xt, yt, rep):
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

    def predict(x):
        return np.argmax(model.predict(x.astype(np.float32), batch_size=256, verbose=0), 1)

    p = predict(xt)
    ptr = predict(xtr)
    rec = dict(k=a.k, c=a.c, rep=rep, seed=seed, params=int(params), epochs=a.epochs, best_val=best, best_epoch=best_ep,
               tf_version=tf.__version__, test_float=float(np.mean(p == truth)),
               train_float=float(np.mean(ptr == np.argmax(ytr, 1))), per_class=per_class(p, truth),
               pred=p.tolist(), truth=truth.tolist(), seconds=round(time.time() - t0, 1))
    with open(os.path.join(a.out, FILE), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"rep={rep} seed={seed} best_val={best:.4f} (epoch {best_ep}) test_float={rec['test_float']:.4f} "
          f"train_float={rec['train_float']:.4f}", flush=True)


def run(a):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    g = make_g(a)
    xtr = np.load(os.path.join(a.data, "x_train.npy"))
    ytr = np.load(os.path.join(a.data, "y_train.npy"))
    xt = np.load(os.path.join(a.data, "x_test.npy"))
    yt = np.load(os.path.join(a.data, "y_test.npy"))
    if g.x.shape != xtr.shape or not np.allclose(g.x, xtr):
        raise SystemExit(f"make_g did not load the data of {a.data}; refusing to train on another data set")
    os.makedirs(a.out, exist_ok=True)
    for rep in range(a.reps):
        if rep in done_reps(a.out):
            print(f"rep {rep} already done, skipped")
            continue
        one_rep(a, g, tf, xtr, ytr, xt, yt, rep)


def ms(vals):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.4f} +- {v.std(ddof=0):.4f}"


def analyze(a):
    recs = sorted((json.loads(l) for l in open(os.path.join(a.out, FILE))), key=lambda r: r["rep"])
    print(f"{len(recs)} model(s), cell k={recs[0]['k']} c={recs[0]['c']}, epochs={recs[0]['epochs']}, TensorFlow {recs[0]['tf_version']}")
    ref_path = os.path.join(a.out, "h3_diag.jsonl")
    ref = sorted((json.loads(l) for l in open(ref_path)), key=lambda r: r["rep"]) if os.path.exists(ref_path) else []
    ref_f = [r["test_float"] for r in ref]
    print("\nfloat accuracy, random split (step 1):        " + (ms(ref_f) + " | " + " ".join(f"{v:.4f}" for v in ref_f) if ref_f else "h3_diag.jsonl not found"))
    print("float accuracy, chronological split (step 4): " + ms([r["test_float"] for r in recs]) + " | " + " ".join(f"{r['test_float']:.4f}" for r in recs))
    print("train accuracy (chronological train windows): " + ms([r["train_float"] for r in recs]) + " | " + " ".join(f"{r['train_float']:.4f}" for r in recs))
    print("best validation accuracy, best epoch:         " + " | ".join(f"{r['best_val']:.4f} (epoch {r['best_epoch']})" for r in recs))
    s3p = os.path.join(a.out, STEP3)
    if os.path.exists(s3p):
        s3 = json.load(open(s3p))
        print(f"\nnaive Bayes (step 3), mean + std: random {s3['random_split']['nb']['both']:.4f}, chronological {s3['chronological']['nb']['both']:.4f}")
    m = float(np.mean([r["test_float"] for r in recs]))
    verdict = "P1 holds (<= 0.92)" if m <= 0.92 else "P2 holds (>= 0.95)" if m >= 0.95 else "mixed (between 0.92 and 0.95)"
    print(f"\nmean float accuracy on the chronological split: {m:.4f} -> {verdict}")
    pc = np.array([[np.nan if v is None else v for v in r["per_class"]] for r in recs])
    print("\nper-class accuracy (mean over models; classes of P3 marked *):")
    for c in range(pc.shape[1]):
        print(f"  class {c}{'*' if c in LATE_CLASSES else ' '} | {np.nanmean(pc[:, c]):.3f} | " + " ".join(f"{v:.3f}" for v in pc[:, c]))
    errs = np.zeros(pc.shape[1])
    conf = {}
    for r in recs:
        p, t = np.array(r["pred"]), np.array(r["truth"])
        for i in np.where(p != t)[0]:
            errs[t[i]] += 1
            conf[(int(t[i]), int(p[i]))] = conf.get((int(t[i]), int(p[i])), 0) + 1
    tot = errs.sum()
    share = errs[LATE_CLASSES].sum() / tot if tot else float("nan")
    print(f"\nerrors over the {len(recs)} models: {int(tot)}; share in classes {LATE_CLASSES} (P3): {share:.3f}")
    print("most frequent confusions (true -> predicted: count over models): " +
          ", ".join(f"{t}->{p}: {n}" for (t, p), n in sorted(conf.items(), key=lambda kv: -kv[1])[:8]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "analyze"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--data", default=CHRONO_DIR)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--c", type=int, default=5)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=500)
    a = ap.parse_args()
    a.out = os.path.expanduser(a.out)
    a.data = os.path.expanduser(a.data)
    {"build": build, "run": run, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
