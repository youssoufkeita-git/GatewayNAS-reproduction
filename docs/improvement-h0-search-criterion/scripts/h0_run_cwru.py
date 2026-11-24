#!/usr/bin/env python3
"""H0 on CWRU: does the GatewayNAS search criterion rank candidates like full training? (PC only)

Own work (Youssouf Keita). Same question and same method as h0_run.py (Melanoma), for the time-series
configuration of the paper. The code of the Run 6 configuration of the reproduction is used as is:
scripts/GatewayNAS_cwru_run6_config.py (official code + stratified split v4 + epochs_to_evaluate = 50).
Its own data split, model(), QAT wrapper, compile_model(), quantize_model() are reused.

Step 1  worker-search : replay the search evaluation of one (k,c): QAT model, batch 16, lr 1e-3,
                        50 x fit(epochs=1), stratified 30% validation (665 / 285). All 50 epochs are kept, so
                        the criterion can be computed for a budget of 3 epochs (code default) and 50 (paper).
Step 2  worker-train  : ground truth = final training of the same (k,c), official recipe for time series:
                        float, 500 epochs, batch 128, lr 1e-2, Adam, stratified 10% validation (855 / 95),
                        best epoch on val_accuracy (strict >, as official), then full-integer PTQ with the
                        official quantize_model. Test: float accuracy, and int8 accuracy with the official
                        test routine (input truncated to uint8) and with rounded input.
Step 3  analyze       : Spearman rank correlation between each criterion and each final accuracy.

Usage (from the scripts folder):
  python h0_run_cwru.py check
  python h0_run_cwru.py run --candidates 3:3 --search-reps 1 --train-reps 1 --search-epochs 3 --train-epochs 3 --out ../results/cwru_smoke
  python h0_run_cwru.py run --search-reps 3 --train-reps 3
  python h0_run_cwru.py analyze
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.expanduser("~/workspace/GatewayNAS/active/datasets/CWRU")
OUT = os.path.join(os.path.dirname(HERE), "results", "cwru")
CANDS = "1:1,2:2,2:4,2:6,3:3,3:5,4:3,4:4,4:6,5:4,6:3,6:4,6:6,7:5,8:4,8:6,9:5,10:4,12:5,14:4"
METRICS = ("loss", "accuracy", "val_loss", "val_accuracy")


def load(out, name):
    p = os.path.join(out, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def append(out, name, rec):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name), "a") as f:
        f.write(json.dumps(rec) + "\n")


def make_g(a):
    from GatewayNAS_cwru_run6_config import GatewayNAS
    x = np.load(os.path.join(a.data, "x_train.npy"))
    y = np.load(os.path.join(a.data, "y_train.npy"))
    return GatewayNAS(0, 0, 0, 0, 0, 0, x=x, y=y, val_split=0.1, cache=True)


def check(a):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    g = make_g(a)
    xt = np.load(os.path.join(a.data, "x_test.npy"))
    yt = np.load(os.path.join(a.data, "y_test.npy"))
    print("x_train", g.x.shape, "range", float(g.x.min()), float(g.x.max()), "| classes", g.num_classes)
    print("x_test ", xt.shape, "range", float(xt.min()), float(xt.max()), "| y_test", yt.shape)
    print("input_shape", g.input_shape, "| epochs_to_evaluate", g.epochs_to_evaluate,
          "| search batch", g.search_batch_size, "lr", g.search_learning_rate)
    print("search split train/val:", len(g.search_train_idx), len(g.search_val_idx),
          "| final split train/val:", len(g.final_train_idx), len(g.final_val_idx))
    for k, c in ((6, 4), (8, 4), (9, 5)):
        m, macc, limited, n = g.model(k, c)
        print(f"model({k},{c}): params {n}, macc {macc}, cells_limited {limited}, layers {len(m.layers)}")


def worker_search(a):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow_model_optimization as tfmot
    g = make_g(a)
    n_ep = a.search_epochs or g.epochs_to_evaluate
    t0 = time.time()
    train_ds, val_ds = g.load_training_and_validation_sets(g.search_batch_size, cache=g.cache)
    model, _, limited, params = g.model(a.k, a.c)
    model = tfmot.quantization.keras.quantize_model(model)
    g.compile_model(model, g.search_learning_rate)
    ep = []
    for _ in range(n_ep):
        h = model.fit(train_ds, epochs=1, validation_data=val_ds, validation_freq=1, verbose=0).history
        ep.append({m: float(h[m][0]) for m in METRICS})
    score = float(np.around(max(e["val_accuracy"] for e in ep), 3))
    append(a.out, "h0_search.jsonl", dict(k=a.k, c=a.c, rep=a.rep, params=int(params), cells_limited=bool(limited),
                                          seconds=time.time() - t0, epochs=ep, score=score))
    print(f"SEARCH k={a.k} c={a.c} rep={a.rep} epochs={n_ep} score={score}", flush=True)


def tflite_accuracy(tf, path, x, y):
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    res = {}
    for mode in ("trunc", "round"):
        ok = 0
        for i in range(len(x)):
            img = x[i:i + 1].astype(np.float32)
            if inp["dtype"] == np.uint8:
                scale, zp = inp["quantization"]
                img = img / scale + zp
            if mode == "trunc":      # official test routine: tf.dtypes.cast(image, tf.uint8)
                data = tf.cast(tf.constant(img), tf.uint8).numpy()
            else:
                data = np.clip(np.rint(img), 0, 255).astype(np.uint8)
            interp.set_tensor(inp["index"], data)
            interp.invoke()
            ok += int(np.argmax(y[i]) == np.argmax(interp.get_tensor(out["index"])))
        res[mode] = ok / len(x)
    return res


def worker_train(a):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    g = make_g(a)
    xt = np.load(os.path.join(a.data, "x_test.npy"))
    yt = np.load(os.path.join(a.data, "y_test.npy"))
    train_ds, val_ds = g.load_training_and_validation_sets(128, cache=g.cache, use_final_split=True)
    model, _, _, params = g.model(a.k, a.c)
    g.compile_model(model, 0.01)
    os.makedirs(a.out, exist_ok=True)
    logp = os.path.join(a.out, f"h0_train_k{a.k}_c{a.c}_r{a.rep}.csv")
    open(logp, "w").write("epoch,loss,accuracy,val_loss,val_accuracy\n")
    t0, best, best_ep, best_w, vals = time.time(), 0.0, 0, None, []
    for e in range(a.train_epochs):
        h = model.fit(train_ds, epochs=1, validation_data=val_ds, validation_freq=1, verbose=0).history
        v = float(h["val_accuracy"][0]); vals.append(v)
        if v > best:                                   # strict >, as in the official final training
            best, best_ep, best_w = v, e + 1, model.get_weights()
        open(logp, "a").write(f"{e+1},{h['loss'][0]:.5f},{h['accuracy'][0]:.5f},{h['val_loss'][0]:.5f},{v:.5f}\n")
        if (e + 1) % 50 == 0 or e + 1 == a.train_epochs:
            print(f"k={a.k} c={a.c} epoch {e+1}/{a.train_epochs} val_acc={v:.4f} best={best:.4f}", flush=True)
    model.set_weights(best_w)
    pred = model.predict(xt, batch_size=128, verbose=0)
    test_float = float(np.mean(np.argmax(pred, 1) == np.argmax(yt, 1)))
    tfl = os.path.join(a.out, f"tmp_{a.k}_{a.c}_{a.rep}.tflite")
    g.quantize_model(model, tfl, train_ds)             # official full-integer PTQ, 150 calibration samples
    q = tflite_accuracy(tf, tfl, xt, yt)
    os.remove(tfl)
    append(a.out, "h0_train.jsonl", dict(k=a.k, c=a.c, rep=a.rep, params=int(params), seconds=time.time() - t0,
                                         best_val_acc=best, best_epoch=best_ep, val_last10=float(np.mean(vals[-10:])),
                                         test_float=test_float, test_int8_trunc=q["trunc"], test_int8_round=q["round"]))
    print(f"TRAIN k={a.k} c={a.c} rep={a.rep} best_val={best:.4f} float={test_float:.4f} "
          f"int8_trunc={q['trunc']:.4f} int8_round={q['round']:.4f}", flush=True)


def run(a):
    cands = [tuple(int(v) for v in s.split(":")) for s in a.candidates.split(",")]
    common = ["--out", a.out, "--data", a.data, "--train-epochs", str(a.train_epochs)]
    if a.search_epochs:
        common += ["--search-epochs", str(a.search_epochs)]

    def call(kind, k, c, rep):
        r = subprocess.run([sys.executable, os.path.abspath(__file__), kind, "--k", str(k), "--c", str(c),
                            "--rep", str(rep)] + common)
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
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    return float("nan") if ra.std() == 0 or rb.std() == 0 else float(np.corrcoef(ra, rb)[0, 1])


def criteria(T):
    """Criteria computed from the first T epochs of a search replay."""
    def sc(r): return float(np.around(max(e["val_accuracy"] for e in r["epochs"][:T]), 3))
    return {
        f"official score (max val acc, {T} ep)": sc,
        f"val acc epoch {T}": lambda r: r["epochs"][T - 1]["val_accuracy"],
        f"TSE E=1 (minus train loss ep {T})": lambda r: -r["epochs"][T - 1]["loss"],
        f"TSE E=3 (minus sum last 3 train losses, ep {T})": lambda r: -sum(e["loss"] for e in r["epochs"][T - 3:T]),
    }


def analyze(a):
    S, T = load(a.out, "h0_search.jsonl"), load(a.out, "h0_train.jsonl")
    keys = sorted({(r["k"], r["c"]) for r in S} & {(r["k"], r["c"]) for r in T})
    if len(keys) < 3:
        print(f"only {len(keys)} candidate(s) with both search and training results, need at least 3")
        return
    n_ep = min(len(r["epochs"]) for r in S)
    budgets = [b for b in (3, 50) if b <= n_ep]
    crit = {}
    for b in budgets:
        crit.update(criteria(b))
    truth = {"best val acc (95 samples)": lambda r: r["best_val_acc"],
             "mean val acc last 10 ep": lambda r: r["val_last10"],
             "test acc float (240)": lambda r: r["test_float"],
             "test acc int8 trunc": lambda r: r["test_int8_trunc"],
             "test acc int8 round": lambda r: r["test_int8_round"]}
    cv = {n: [] for n in crit}; tv = {n: [] for n in truth}; rows = []
    for key in keys:
        s = [r for r in S if (r["k"], r["c"]) == key]; t = [r for r in T if (r["k"], r["c"]) == key]
        for n, f in crit.items():
            cv[n].append(float(np.mean([f(r) for r in s])))
        for n, f in truth.items():
            tv[n].append(float(np.mean([f(r) for r in t])))
        rows.append((key, s[0]["params"], len(s), len(t), float(np.std([x["test_float"] for x in t], ddof=1)) if len(t) > 1 else float("nan")))
    ref = "test acc float (240)"
    order = np.argsort(tv[ref])[::-1]
    c3 = f"official score (max val acc, 3 ep)"; c50 = "official score (max val acc, 50 ep)"
    print(f"\n{len(keys)} candidates, sorted by float test accuracy (best first); means over repeats")
    print("  k   c   params | off3 | off50 | best val | float | int8 trunc | int8 round | sd float | n search/train")
    for i in order:
        (k, c), p, ns, nt, sd = rows[i]
        o50 = f"{cv[c50][i]:5.3f}" if c50 in cv else "  n/a"
        print(f"{k:3d} {c:3d} {p:8d} | {cv[c3][i]:.3f} | {o50} | {tv['best val acc (95 samples)'][i]:8.4f} | "
              f"{tv[ref][i]:.4f} | {tv['test acc int8 trunc'][i]:10.4f} | {tv['test acc int8 round'][i]:10.4f} | "
              f"{sd:8.4f} | {ns}/{nt}")
    print("\nSpearman rank correlation (criterion vs final accuracy)")
    out = ["criterion," + ",".join(truth)]
    print(f"{'':52s}" + "".join(f"{n:>27s}" for n in truth))
    for cn in crit:
        vals = [spearman(cv[cn], tv[tn]) for tn in truth]
        print(f"{cn:52s}" + "".join(f"{v:27.3f}" for v in vals))
        out.append(cn + "," + ",".join(f"{v:.4f}" for v in vals))
    pv = [r[1] for r in rows]
    print(f"{'number of parameters (reference)':52s}" + "".join(f"{spearman(pv, tv[tn]):27.3f}" for tn in truth))
    open(os.path.join(a.out, "h0_spearman.csv"), "w").write("\n".join(out) + "\n")
    for b in budgets:
        reps = {}
        for r in S:
            reps.setdefault((r["k"], r["c"]), []).append(float(np.around(max(e["val_accuracy"] for e in r["epochs"][:b]), 3)))
        sd = [np.std(v, ddof=1) for v in reps.values() if len(v) > 1]
        if sd:
            print(f"Noise of the official score ({b} ep) between repeats of the same (k,c): mean std = {np.mean(sd):.4f}")
    sdt = [r[4] for r in rows if not np.isnan(r[4])]
    if sdt:
        print(f"Noise of the float test accuracy between final trainings: mean std = {np.mean(sdt):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "analyze", "worker-search", "worker-train"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--candidates", default=CANDS)
    ap.add_argument("--search-reps", type=int, default=3)
    ap.add_argument("--train-reps", type=int, default=3)
    ap.add_argument("--search-epochs", type=int, default=None, help="default: epochs_to_evaluate of the copied code (50)")
    ap.add_argument("--train-epochs", type=int, default=500)
    ap.add_argument("--k", type=int); ap.add_argument("--c", type=int); ap.add_argument("--rep", type=int, default=0)
    a = ap.parse_args()
    {"check": check, "run": run, "analyze": analyze, "worker-search": worker_search, "worker-train": worker_train}[a.cmd](a)


if __name__ == "__main__":
    main()
