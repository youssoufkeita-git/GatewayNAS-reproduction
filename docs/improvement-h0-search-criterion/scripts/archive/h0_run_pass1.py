#!/usr/bin/env python3
"""H0: does the GatewayNAS search criterion rank candidates like full training? (Melanoma, PC only)

Own work (Youssouf Keita). The official file is never modified: scripts/GatewayNAS_official_copy.py
is imported and its own data loading, model(), QAT wrapper and compile_model() are reused.

Step 1  worker-search : replay the exact search evaluation of one (k,c): QAT model, batch 16, lr 1e-3,
                        3 x fit(epochs=1), 30% validation. Keeps the 3 epochs of loss / acc / val_loss / val_acc.
Step 2  worker-train  : ground truth = final training of the same (k,c) with the paper protocol
                        (same recipe as paper_protocol/train.py: float, 100 epochs, batch 128, lr 1e-2, Adam,
                        10% validation, seed 11 for the split, flips + rotations, checkpoint on val_accuracy).
Step 3  analyze       : Spearman rank correlation between each search criterion and the final accuracy.

Usage (from the scripts folder):
  python h0_run.py check
  python h0_run.py run --candidates 3:1 --train-epochs 2 --search-reps 1 --out ../results/smoke
  python h0_run.py run
  python h0_run.py analyze
"""
import argparse, ast, json, math, os, re, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SEARCH_SCRIPT = os.path.expanduser("~/workspace/GatewayNAS/active/official_source/search_melanoma.py")
OUT = os.path.join(os.path.dirname(HERE), "results")
CANDS = "1:0,2:2,3:1,3:3,4:2,4:4,5:2,6:3,6:5,7:3,8:3,8:5,9:3,9:4,10:4,11:5,12:4,14:5,16:4,2:1"


def read_cfg(path):
    """Read dataset paths, input shape and val_split from the Melanoma search script (text only, no execution)."""
    txt = open(path).read()

    def last(name, default=None):
        m = re.findall(rf"^{name}\s*=\s*([^#\n]+)", txt, re.M)
        return ast.literal_eval(m[-1].strip()) if m else default

    base = os.path.dirname(os.path.abspath(path))
    cfg = dict(train=last("path_to_training_set"), test=last("path_to_test_set"),
               val_split=last("val_split", 0.3), input_shape=tuple(last("input_shape", (50, 50, 3))))
    for key in ("train", "test"):
        if cfg[key] and not os.path.isabs(cfg[key]):
            cfg[key] = os.path.normpath(os.path.join(base, cfg[key]))
    if not cfg["train"]:
        sys.exit(f"path_to_training_set not found in {path}")
    return cfg


def load(out, name):
    p = os.path.join(out, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def append(out, name, rec):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name), "a") as f:
        f.write(json.dumps(rec) + "\n")


def build_paper(tf, k, c, size, n_classes):
    """Same architecture as paper_protocol/train.py (images)."""
    L = tf.keras.layers
    inp = tf.keras.Input(shape=tuple(size) + (3,))
    x = L.Rescaling(1.0 / 255)(inp)
    n = k
    x = L.Conv2D(n, (3, 3), padding="same")(x)
    for i in range(1, c + 1):
        n = math.ceil(n + 2.0 ** (1 - i) * n)
        x = L.MaxPooling2D((2, 2), strides=(2, 2), padding="valid")(x)
        x = L.Conv2D(n, (3, 3), padding="same")(x)
        x = L.BatchNormalization()(x)
        x = L.Activation("relu")(x)
    x = L.GlobalAveragePooling2D()(x)
    return tf.keras.Model(inp, L.Dense(n_classes, activation="softmax")(x))


def make_official(cfg):
    from GatewayNAS_official_copy import GatewayNAS
    return GatewayNAS(0, 0, 0, 0, 0, 0, path_to_images=cfg["train"], val_split=cfg["val_split"],
                      cache=False, input_shape=cfg["input_shape"])


def check(a):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    cfg = read_cfg(a.search_script)
    print("config read from search script:", cfg)
    for p in (cfg["train"], cfg["test"]):
        print("exists" if p and os.path.isdir(p) else "MISSING", p)
    g = make_official(cfg)
    k, c = 9, 4
    off = g.model(k, c)[0]
    mine = build_paper(tf, k, c, cfg["input_shape"][:2], g.num_classes)
    print("official model layers:", [type(l).__name__ for l in off.layers])
    print("paper builder layers :", [type(l).__name__ for l in mine.layers])
    print(f"params (k={k}, c={c}): official {off.count_params()}  paper builder {mine.count_params()}")


def worker_search(a):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow_model_optimization as tfmot
    cfg = read_cfg(a.search_script)
    g = make_official(cfg)
    t0 = time.time()
    train_ds, val_ds = g.load_training_and_validation_sets(g.search_batch_size, cache=g.cache)
    model = g.model(a.k, a.c)[0]
    params = int(model.count_params())
    model = tfmot.quantization.keras.quantize_model(model)
    g.compile_model(model, g.search_learning_rate)
    ep = []
    for _ in range(g.epochs_to_evaluate):
        h = model.fit(train_ds, epochs=1, validation_data=val_ds, validation_freq=1, verbose=2).history
        ep.append({m: float(h[m][0]) for m in ("loss", "accuracy", "val_loss", "val_accuracy")})
    score = float(np.around(max(e["val_accuracy"] for e in ep), 3))   # official: max val acc, 3 decimals
    append(a.out, "h0_search.jsonl", dict(k=a.k, c=a.c, rep=a.rep, params=params, seconds=time.time() - t0,
                                          epochs=ep, score=score))
    print(f"SEARCH k={a.k} c={a.c} rep={a.rep} score={score}")


def worker_train(a):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    cfg = read_cfg(a.search_script)
    size = cfg["input_shape"][:2]
    BATCH, LR, VAL, SEED = 128, 1e-2, 0.1, 11

    def ld(subset):
        return tf.keras.utils.image_dataset_from_directory(
            cfg["train"], labels="inferred", label_mode="categorical", color_mode="rgb", batch_size=BATCH,
            image_size=size, shuffle=True, seed=SEED, validation_split=VAL, subset=subset)

    train_ds, val_ds = ld("training"), ld("validation")
    n_classes = len(train_ds.class_names)
    aug = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal"), tf.keras.layers.RandomRotation(0.2)])
    train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y),
                            num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    if a.truth_model == "official":
        model = make_official(cfg).model(a.k, a.c)[0]     # same model as the one scored by the search
    else:
        model = build_paper(tf, a.k, a.c, size, n_classes)  # architecture as written in the paper text
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LR), loss="categorical_crossentropy",
                  metrics=["accuracy"])
    os.makedirs(a.out, exist_ok=True)
    ckpt = os.path.join(a.out, f"tmp_best_{a.k}_{a.c}_{a.rep}.keras")
    logp = os.path.join(a.out, f"h0_train_k{a.k}_c{a.c}_r{a.rep}.csv")
    open(logp, "w").write("epoch,loss,accuracy,val_loss,val_accuracy\n")
    t0, best, best_ep, vals = time.time(), -1.0, 0, []
    for e in range(a.train_epochs):
        h = model.fit(train_ds, epochs=1, validation_data=val_ds, verbose=0).history
        v = float(h["val_accuracy"][0]); vals.append(v)
        if v > best:
            best, best_ep = v, e + 1
            best_w = model.get_weights()
        open(logp, "a").write(f"{e+1},{h['loss'][0]:.5f},{h['accuracy'][0]:.5f},{h['val_loss'][0]:.5f},{v:.5f}\n")
        print(f"k={a.k} c={a.c} epoch {e+1}/{a.train_epochs} val_acc={v:.4f} best={best:.4f}", flush=True)
    test_acc = None
    if cfg["test"] and os.path.isdir(cfg["test"]):
        model.set_weights(best_w)
        best_model = model
        test_ds = tf.keras.utils.image_dataset_from_directory(
            cfg["test"], labels="inferred", label_mode="categorical", color_mode="rgb", batch_size=BATCH,
            image_size=size, shuffle=False)
        best_model.compile(loss="categorical_crossentropy", metrics=["accuracy"])
        test_acc = float(best_model.evaluate(test_ds, verbose=0)[1])
    if os.path.exists(ckpt):
        os.remove(ckpt)
    append(a.out, "h0_train.jsonl", dict(k=a.k, c=a.c, rep=a.rep, params=int(model.count_params()),
                                         truth_model=a.truth_model,
                                         seconds=time.time() - t0, best_val_acc=best, best_epoch=best_ep,
                                         val_last10=float(np.mean(vals[-10:])), test_acc=test_acc))
    print(f"TRAIN k={a.k} c={a.c} rep={a.rep} best_val={best:.4f} test={test_acc}")


def run(a):
    cands = [tuple(int(v) for v in s.split(":")) for s in a.candidates.split(",")]
    common = ["--out", a.out, "--search-script", a.search_script, "--train-epochs", str(a.train_epochs),
              "--truth-model", a.truth_model]

    def call(kind, k, c, rep):
        cmd = [sys.executable, os.path.abspath(__file__), kind, "--k", str(k), "--c", str(c), "--rep", str(rep)] + common
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"FAILED {kind} k={k} c={c} rep={rep}", flush=True)

    done_s = {(r["k"], r["c"], r["rep"]) for r in load(a.out, "h0_search.jsonl")}
    done_t = {(r["k"], r["c"], r["rep"]) for r in load(a.out, "h0_train.jsonl")}
    for rep in range(a.search_reps):
        for k, c in cands:
            if (k, c, rep) not in done_s:
                call("worker-search", k, c, rep)
    for rep in range(a.train_reps):
        for k, c in cands:
            if (k, c, rep) not in done_t:
                call("worker-train", k, c, rep)
    analyze(a)


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x)
    r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    return float("nan") if ra.std() == 0 or rb.std() == 0 else float(np.corrcoef(ra, rb)[0, 1])


def analyze(a):
    S, T = load(a.out, "h0_search.jsonl"), load(a.out, "h0_train.jsonl")
    keys = sorted({(r["k"], r["c"]) for r in S} & {(r["k"], r["c"]) for r in T})
    if len(keys) < 3:
        print(f"only {len(keys)} candidate(s) with both search and training results, need at least 3")
        return
    crit = {
        "official score (max val acc, 3 ep)": lambda r: r["score"],
        "val acc epoch 3": lambda r: r["epochs"][-1]["val_accuracy"],
        "TSE E=1 (minus train loss ep 3)": lambda r: -r["epochs"][-1]["loss"],
        "TSE E=3 (minus sum train loss)": lambda r: -sum(e["loss"] for e in r["epochs"]),
    }
    truth = {"best val acc (100 ep)": lambda r: r["best_val_acc"],
             "mean val acc last 10 ep": lambda r: r["val_last10"],
             "test acc of best ckpt": lambda r: r["test_acc"]}
    cv = {n: [] for n in crit}; tv = {n: [] for n in truth}; rows = []
    for key in keys:
        s = [r for r in S if (r["k"], r["c"]) == key]; t = [r for r in T if (r["k"], r["c"]) == key]
        for n, f in crit.items():
            cv[n].append(float(np.mean([f(r) for r in s])))
        for n, f in truth.items():
            vals = [f(r) for r in t]
            tv[n].append(float(np.mean(vals)) if all(v is not None for v in vals) else float("nan"))
        rows.append((key, s[0]["params"]))
    order = np.argsort(tv["test acc of best ckpt"] if not np.isnan(tv["test acc of best ckpt"]).any()
                       else tv["mean val acc last 10 ep"])[::-1]
    print(f"\n{len(keys)} candidates, sorted by final accuracy (best first)")
    print("  k   c   params | official | TSE-E1 loss | best val | last10 val | test")
    for i in order:
        (k, c), p = rows[i]
        print(f"{k:3d} {c:3d} {p:8d} | {cv['official score (max val acc, 3 ep)'][i]:8.3f} | "
              f"{-cv['TSE E=1 (minus train loss ep 3)'][i]:11.4f} | {tv['best val acc (100 ep)'][i]:8.4f} | "
              f"{tv['mean val acc last 10 ep'][i]:10.4f} | {tv['test acc of best ckpt'][i]:.4f}")
    print("\nSpearman rank correlation (criterion vs final accuracy)")
    out = ["criterion," + ",".join(truth)]
    print(f"{'':36s}" + "".join(f"{n:>26s}" for n in truth))
    for cn in crit:
        vals = [spearman(cv[cn], tv[tn]) for tn in truth]
        print(f"{cn:36s}" + "".join(f"{v:26.3f}" for v in vals))
        out.append(cn + "," + ",".join(f"{v:.4f}" for v in vals))
    open(os.path.join(a.out, "h0_spearman.csv"), "w").write("\n".join(out) + "\n")
    reps = {}
    for r in S:
        reps.setdefault((r["k"], r["c"]), []).append(r["score"])
    sd = [np.std(v, ddof=1) for v in reps.values() if len(v) > 1]
    if sd:
        print(f"\nNoise of the official score between repeats of the same (k,c): mean std = {np.mean(sd):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "analyze", "worker-search", "worker-train"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--search-script", default=SEARCH_SCRIPT)
    ap.add_argument("--candidates", default=CANDS)
    ap.add_argument("--search-reps", type=int, default=2)
    ap.add_argument("--train-reps", type=int, default=1)
    ap.add_argument("--train-epochs", type=int, default=100)
    ap.add_argument("--truth-model", choices=["official", "paper"], default="official")
    ap.add_argument("--k", type=int); ap.add_argument("--c", type=int); ap.add_argument("--rep", type=int, default=0)
    a = ap.parse_args()
    {"check": check, "run": run, "analyze": analyze, "worker-search": worker_search, "worker-train": worker_train}[a.cmd](a)


if __name__ == "__main__":
    main()
