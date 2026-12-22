"""
H3, step 5 (preparation): inputs for the board measurement, and the PC reference on the same .tflite files.

For each kept .tflite (cell k=9, c=5, repetitions 0..2) and the 240 CWRU test windows, this script
  1. converts the float test input to uint8 with the four variants of step 1
     (trunc_noclip = official routine, trunc_clip, round_noclip, round_clip), using the step 1 code (make_variants);
  2. runs the .tflite on the PC (TensorFlow Lite interpreter, same function as step 1) for each variant and stores
     the predicted classes: this is the PC reference the board is compared with;
  3. saves, for the board run:
       x_test_float.npy                  arm A: the float input, converted by the ST tool itself
       rep<r>_<variant>_u8.npy           arms B: the uint8 bytes of each variant
       rep<r>_<variant>_f32grid.npy      fallback for clip variants only: dequantised value + 0.25 input level, so that
                                         truncation and rounding by the tool both give the intended byte
       y_test_onehot.npy                 labels
  4. writes manifest.json (sha256 of every .tflite and array, PC accuracies, accuracies recorded in step 1 for the
     same repetition when the number of epochs is the same).

Nothing is measured on the board here.

Usage (conda env gatewaynas), from this folder:
  python h3_board_prepare.py --models ~/h3_board_models --out ~/h3_board_inputs
Smoke test (on the 3-epoch models, numbers meaningless):
  python h3_board_prepare.py --models ~/h3_board_smoke --out ~/h3_board_smoke_inputs
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from h3_int8_diagnosis import make_variants, int8_predictions, VARIANTS  # same conversion code as step 1

DEFAULT_DATA = os.path.expanduser("~/workspace/GatewayNAS/active/datasets/CWRU")
STEP1_RESULTS = os.path.normpath(os.path.join(HERE, "..", "results", "h3_diag.jsonl"))
CLIP_VARIANTS = ("trunc_clip", "round_clip")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def step1_record(k, c, rep):
    if not os.path.exists(STEP1_RESULTS):
        return None
    for line in open(STEP1_RESULTS):
        r = json.loads(line)
        if r.get("k") == k and r.get("c") == c and r.get("rep") == rep:
            return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="folder with tmp_h3_<k>_<c>_<rep>.tflite")
    ap.add_argument("--data", default=DEFAULT_DATA, help="folder with x_test.npy and y_test.npy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.models, a.data, a.out = (os.path.expanduser(p) for p in (a.models, a.data, a.out))

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    xt = np.load(os.path.join(a.data, "x_test.npy")).astype(np.float32)
    yt = np.load(os.path.join(a.data, "y_test.npy"))
    truth = np.argmax(yt, 1)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "x_test_float.npy"), xt)
    np.save(os.path.join(a.out, "y_test_onehot.npy"), yt)

    paths = sorted(glob.glob(os.path.join(a.models, "tmp_h3_*_*_*.tflite")))
    if not paths:
        raise SystemExit(f"no tmp_h3_*.tflite in {a.models}")

    manifest = dict(x_test_sha256=sha256(os.path.join(a.data, "x_test.npy")),
                    y_test_sha256=sha256(os.path.join(a.data, "y_test.npy")),
                    n_windows=int(len(xt)), tf_version=tf.__version__, models=[])
    for path in paths:
        k, c, rep = (int(g) for g in re.search(r"tmp_h3_(\d+)_(\d+)_(\d+)\.tflite$", path).groups())
        interp = tf.lite.Interpreter(model_path=path)
        interp.allocate_tensors()
        inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
        if inp["dtype"] != np.uint8:
            raise SystemExit(f"unexpected input dtype {inp['dtype']} in {path}")
        assert tuple(inp["shape"]) == (1,) + tuple(xt.shape[1:]), (inp["shape"], xt.shape)
        scale, zp = inp["quantization"]
        raw = (xt / np.float32(scale) + np.float32(zp)).astype(np.float32)
        variants = make_variants(tf, raw)

        rec = dict(file=os.path.basename(path), k=k, c=c, rep=rep, sha256=sha256(path),
                   input_scale=float(scale), input_zero_point=int(zp), variants={})
        s1 = step1_record(k, c, rep)
        for name in VARIANTS:
            d = variants[name]
            pred = int8_predictions(interp, inp, out, d)
            acc = float(np.mean(pred == truth))
            f_u8 = f"rep{rep}_{name}_u8.npy"
            f_pred = f"rep{rep}_{name}_pc_pred.npy"
            np.save(os.path.join(a.out, f_u8), d)
            np.save(os.path.join(a.out, f_pred), pred.astype(np.int64))
            v = dict(pc_acc=acc, pc_correct=int(np.sum(pred == truth)), u8_file=f_u8,
                     u8_sha256=sha256(os.path.join(a.out, f_u8)), pc_pred_file=f_pred,
                     min=int(d.min()), max=int(d.max()))
            if name in CLIP_VARIANTS:
                grid = ((d.astype(np.float32) - np.float32(zp) + np.float32(0.25)) * np.float32(scale)).astype(np.float32)
                f_grid = f"rep{rep}_{name}_f32grid.npy"
                np.save(os.path.join(a.out, f_grid), grid)
                v["f32grid_file"] = f_grid
            if s1 is not None:
                v["step1_recorded_acc"] = s1["variants"][name]["uint8_input_acc"]
                v["step1_epochs"] = s1.get("epochs")
            rec["variants"][name] = v
        manifest["models"].append(rec)

        print(f"rep {rep}  scale={scale:.8f} zp={zp}")
        for name in VARIANTS:
            v = rec["variants"][name]
            extra = ""
            if "step1_recorded_acc" in v:
                extra = f"   step 1 recorded {v['step1_recorded_acc']:.4f}"
            print(f"  {name:13s} PC acc {v['pc_acc']:.4f} ({v['pc_correct']}/{len(xt)}){extra}")

    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"written: {a.out}/manifest.json")
    print("Note: a gap with the step 1 recorded accuracy only means the retraining is not bit-identical "
          "(or the number of epochs differs, as in a smoke test). The board is compared with the PC accuracy above, "
          "computed on the same .tflite.")


if __name__ == "__main__":
    main()
