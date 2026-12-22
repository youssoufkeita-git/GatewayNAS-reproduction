"""
H3, step 5 (preparation): re-run the step 1 training with the same code and the same seeds, but keep the .tflite files.

h3_int8_diagnosis.py deletes each temporary .tflite at the end of a repetition. This wrapper runs that script
unchanged (same code path, seeds 100 + rep) and only prevents the deletion of .tflite files, so that the board
measurement uses exactly the models whose PC reference is computed in h3_board_prepare.py.

Usage (conda env gatewaynas), from this folder:
  python h3_board_keep_models.py run --k 9 --c 5 --reps 3 --out ~/h3_board_models
Smoke test (not kept):
  python h3_board_keep_models.py run --k 9 --c 5 --reps 1 --epochs 3 --out ~/h3_board_smoke

Check afterwards that the .tflite files exist in the --out folder. If the step 1 script trains each repetition in a
subprocess, the patch does not reach it and no .tflite is kept: this wrapper prints a warning in that case.
"""
import glob
import os
import runpy
import sys

_real_remove = os.remove


def _keep_tflite(path, *args, **kwargs):
    if str(path).endswith(".tflite"):
        print(f"kept {path}", flush=True)
        return None
    return _real_remove(path, *args, **kwargs)


os.remove = _keep_tflite

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "h3_int8_diagnosis.py")

out = None
for i, tok in enumerate(sys.argv):
    if tok == "--out" and i + 1 < len(sys.argv):
        out = os.path.expanduser(sys.argv[i + 1])

sys.argv[0] = TARGET
runpy.run_path(TARGET, run_name="__main__")

if out is not None:
    kept = sorted(glob.glob(os.path.join(out, "tmp_h3_*_*_*.tflite")))
    if kept:
        print(f"{len(kept)} .tflite file(s) kept in {out}")
    else:
        print(f"WARNING: no .tflite found in {out}. The patch did not reach the training code.")
