"""
H3, step 1: where does the int8 accuracy loss on CWRU come from?  (diagnosis only, no change to the method)

Question: the official test routine converts the float input to uint8 with tf.cast (truncation, no clipping).
The comparison "truncated vs rounded" used in H0 changed two things at once: rounding AND clipping to [0, 255].
This script separates them, on the same trained model and the same .tflite file:

  variants of the input conversion (2 x 2):
    trunc_noclip  official routine (tf.cast to uint8)
    trunc_clip    truncation, then clip to [0, 255]
    round_noclip  rounding, no clipping (tf.cast of the rounded values)
    round_clip    rounding and clipping (the "round" variant of H0)
  for each variant:
    uint8-input accuracy (240 test windows, the .tflite model, internal layers in int8)
    float accuracy when the float model receives the DEQUANTIZED input of that variant
      (isolates the input conversion from the int8 arithmetic inside the network)
    mean error and mean absolute error of the dequantized input, in input levels (1 level = input scale)
  controls:
    float accuracy with the exact input, and with the input shifted by -0.5 and +0.5 level
    fraction of input values outside [0, 255] before the cast, and the representable input range (from the calibration scale and zero point)

Same training recipe as h0_run_cwru.py worker-train (float, 500 epochs, batch 128, lr 1e-2, best validation epoch,
official full-integer conversion with 150 calibration samples). One difference: the random seed is fixed
(100 + rep) so that a repetition can be reproduced.

Usage (conda env gatewaynas), from this folder:
  python h3_int8_diagnosis.py run --k 9 --c 5 --reps 3
  python h3_int8_diagnosis.py analyze
Smoke test (not kept):
  python h3_int8_diagnosis.py run --k 9 --c 5 --reps 1 --epochs 3 --out ~/h3_smoke
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEP = os.path.normpath(os.path.join(HERE, "..", "..", "improvement-h0-search-criterion", "scripts"))
sys.path.insert(0, DEP)
from h0_run_cwru import make_g, DATA  # same data and CWRU Run 6 configuration as H0

OUT = os.path.normpath(os.path.join(HERE, "..", "results"))
VARIANTS = ("trunc_noclip", "trunc_clip", "round_noclip", "round_clip")
FILE = "h3_diag.jsonl"


def make_variants(tf, raw):
    """raw = x / scale + zero_point (float32). Returns {variant: uint8 array}."""
    v = {}
    v["trunc_noclip"] = tf.cast(tf.constant(raw), tf.uint8).numpy()          # official test routine
    v["trunc_clip"] = np.clip(raw, 0, 255).astype(np.uint8)
    v["round_noclip"] = tf.cast(tf.constant(np.rint(raw)), tf.uint8).numpy()
    v["round_clip"] = np.clip(np.rint(raw), 0, 255).astype(np.uint8)
    return v


def int8_predictions(interp, inp, out, data):
    pred = np.empty(len(data), dtype=np.int64)
    for i in range(len(data)):
        interp.set_tensor(inp["index"], np.ascontiguousarray(data[i:i + 1]))
        interp.invoke()
        pred[i] = int(np.argmax(interp.get_tensor(out["index"])))
    return pred


def per_class(pred, truth):
    return [float(np.mean(pred[truth == c] == c)) if np.any(truth == c) else None for c in range(int(truth.max()) + 1)]


def done_reps(out):
    p = os.path.join(out, FILE)
    return {json.loads(l)["rep"] for l in open(p)} if os.path.exists(p) else set()


def one_rep(a, g, tf, xt, yt, rep):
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

    def facc(x):
        return float(np.mean(np.argmax(model.predict(x, batch_size=128, verbose=0), 1) == truth))

    os.makedirs(a.out, exist_ok=True)
    tfl = os.path.join(a.out, f"tmp_h3_{a.k}_{a.c}_{rep}.tflite")
    g.quantize_model(model, tfl, train_ds)             # official full-integer conversion, 150 calibration samples
    interp = tf.lite.Interpreter(model_path=tfl)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    if inp["dtype"] != np.uint8:
        raise SystemExit(f"unexpected input dtype {inp['dtype']}")
    scale, zp = inp["quantization"]
    assert tuple(inp["shape"]) == (1,) + tuple(xt.shape[1:]), (inp["shape"], xt.shape)
    xt = xt.astype(np.float32)
    raw = (xt / np.float32(scale) + np.float32(zp)).astype(np.float32)
    outside = (raw < 0) | (raw > 255)

    rec = dict(k=a.k, c=a.c, rep=rep, seed=seed, params=int(params), epochs=a.epochs, best_val=best, best_epoch=best_ep,
               tf_version=tf.__version__,
               cast_probe=tf.cast(tf.constant([-1.3, -0.4, 255.4, 256.3, 300.7], tf.float32), tf.uint8).numpy().tolist(),
               scale=float(scale), zero_point=int(zp),
               repr_min=float((0 - zp) * scale), repr_max=float((255 - zp) * scale),
               x_train_min=float(g.x.min()), x_train_max=float(g.x.max()),
               x_test_min=float(xt.min()), x_test_max=float(xt.max()),
               raw_min=float(raw.min()), raw_max=float(raw.max()),
               frac_values_outside=float(outside.mean()), frac_windows_outside=float(outside.reshape(len(raw), -1).any(1).mean()),
               test_float=facc(xt), float_shift_minus_half=facc(xt - np.float32(0.5 * scale)),
               float_shift_plus_half=facc(xt + np.float32(0.5 * scale)), variants={})
    data = make_variants(tf, raw)
    for name in VARIANTS:
        d = data[name]
        pred = int8_predictions(interp, inp, out, d)
        deq = ((d.astype(np.float32) - np.float32(zp)) * np.float32(scale)).astype(np.float32)
        err = (deq - xt) / np.float32(scale)
        rec["variants"][name] = dict(uint8_input_acc=float(np.mean(pred == truth)), float_on_deq_acc=facc(deq),
                                     bias_levels=float(err.mean()), mae_levels=float(np.abs(err).mean()),
                                     int8_per_class=per_class(pred, truth))
    os.remove(tfl)
    rec["seconds"] = time.time() - t0
    with open(os.path.join(a.out, FILE), "a") as f:
        f.write(json.dumps(rec) + "\n")
    v = rec["variants"]
    print(f"REP {rep}: float={rec['test_float']:.4f} | uint8-input trunc_noclip={v['trunc_noclip']['uint8_input_acc']:.4f} "
          f"trunc_clip={v['trunc_clip']['uint8_input_acc']:.4f} round_noclip={v['round_noclip']['uint8_input_acc']:.4f} "
          f"round_clip={v['round_clip']['uint8_input_acc']:.4f} | outside={rec['frac_values_outside']:.4f}", flush=True)


def run(a):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    g = make_g(a)
    xt = np.load(os.path.join(a.data, "x_test.npy"))
    yt = np.load(os.path.join(a.data, "y_test.npy"))
    for rep in range(a.reps):
        if rep in done_reps(a.out):
            print(f"rep {rep} already done, skipped")
            continue
        one_rep(a, g, tf, xt, yt, rep)


def ms(vals):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.4f} +- {v.std(ddof=0):.4f}"


def analyze(a):
    p = os.path.join(a.out, FILE)
    recs = [json.loads(l) for l in open(p)]
    print(f"{len(recs)} repetition(s), cell k={recs[0]['k']} c={recs[0]['c']}, epochs={recs[0]['epochs']}")
    print(f"TensorFlow {recs[0]['tf_version']}; tf.cast to uint8 of [-1.3, -0.4, 255.4, 256.3, 300.7] gives {recs[0]['cast_probe']}")
    print(f"input scale {ms([r['scale'] for r in recs])}, zero point {[r['zero_point'] for r in recs]}")
    print(f"representable input range min {ms([r['repr_min'] for r in recs])}  max {ms([r['repr_max'] for r in recs])}")
    print(f"x_train range           min {ms([r['x_train_min'] for r in recs])}  max {ms([r['x_train_max'] for r in recs])}")
    print(f"x_test range            min {ms([r['x_test_min'] for r in recs])}  max {ms([r['x_test_max'] for r in recs])}")
    print(f"values outside [0,255] before the cast: {ms([r['frac_values_outside'] for r in recs])}  "
          f"windows with at least one: {ms([r['frac_windows_outside'] for r in recs])}")
    print(f"\nfloat, exact input         {ms([r['test_float'] for r in recs])}")
    print(f"float, input shifted -0.5  {ms([r['float_shift_minus_half'] for r in recs])}")
    print(f"float, input shifted +0.5  {ms([r['float_shift_plus_half'] for r in recs])}")
    print("\nvariant        | uint8-input accuracy | float on dequantized | input bias (levels) | mean abs error (levels)")
    for n in VARIANTS:
        rows = [r["variants"][n] for r in recs]
        print(f"{n:14s} | {ms([x['uint8_input_acc'] for x in rows])} | {ms([x['float_on_deq_acc'] for x in rows])}  | "
              f"{ms([x['bias_levels'] for x in rows])} | {ms([x['mae_levels'] for x in rows])}")
    print("\nper repetition (float | trunc_noclip | trunc_clip | round_noclip | round_clip):")
    for r in recs:
        v = r["variants"]
        print(f"  rep {r['rep']}: {r['test_float']:.4f} | " + " | ".join(f"{v[n]['uint8_input_acc']:.4f}" for n in VARIANTS))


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
