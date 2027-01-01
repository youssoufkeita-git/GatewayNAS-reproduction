#!/usr/bin/env python3
"""Step 1 of the Algorithm 3 stability study (2027-01-01): validation loss versus
validation accuracy as the search score, read from the existing H0 search logs.

NO TRAINING. This script only reads:
  docs/improvement-h0-search-criterion/results/h0_search.jsonl   (Melanoma, 20 cells x 2 replays)
  docs/improvement-h0-search-criterion/results/h0_train.jsonl    (full trainings, used only for the test reference)

Question: does a loss-based score choose another cell than the official accuracy
score, and how large is the replay noise of each score compared with the gaps
between the best cells?

PREDICTIONS, written before the first run (they are judged afterwards):
  P1. The mean per-cell standard deviation between the two replays of the official
      score (max val accuracy over the 3 epochs) is between 0.008 and 0.015
      (H0 reported 0.0113).
  P2. At least 3 cells are within one standard deviation of the best official score,
      so the cell with the highest official score is not separable from the next ones.
  P3. The argmax cell under the loss score differs from the argmax cell under the
      official score in at least one of the two replays.
  P4. The rank correlation between the two replays is not higher for the loss score
      than 0.05 above the official score (no large gain in stability).

Changes made before the first commit, after an external methodological review (none
chosen from the results): completeness check (exactly one record per cell and replay),
an extra loss metric taken at the epoch of best accuracy, sensitivity of the
"equivalent cells" tolerance (0.5, 1 and 2 std), ties reported on rounded and unrounded
scores, explicit test metric (no guessing), and a clear split between SELECTION (which
cell is chosen) and STABILITY (rank agreement between replays). A different selected
cell is not an improvement by itself. The author had already seen a preview on the
pasted logs (rounded to 4 decimals) before these changes; the predictions above were
written before that preview.

Limits (stated before running): only 20 hand-picked cells, not the GatewayNAS search
path; 2 replays per cell; one dataset. A global argmax over these 20 cells is not
what GatewayNAS selects. Nothing here is a result about the deployed search.
"""
import json
import math
import os
import sys

import numpy as np

BASE = "docs/improvement-h0-search-criterion/results"
SEARCH = os.path.join(BASE, "h0_search.jsonl")
TRAIN = os.path.join(BASE, "h0_train.jsonl")


def rank(a):
    a = np.asarray(a, dtype=float)
    order = a.argsort()
    r = np.empty(len(a))
    r[order] = np.arange(len(a), dtype=float)
    for v in np.unique(a):
        m = a == v
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def metrics(rec):
    ep = rec["epochs"]
    va = [e["val_accuracy"] for e in ep]
    vl = [e["val_loss"] for e in ep]
    ib = int(np.argmax(va))
    return {
        "acc_max (official)": max(va),
        "acc_last": va[-1],
        "loss_min": min(vl),
        "loss_at_best_acc_epoch": vl[ib],
        "loss_last": vl[-1],
    }


def main():
    rows = [json.loads(l) for l in open(SEARCH) if l.strip()]
    cells = sorted({(r["k"], r["c"]) for r in rows})
    reps = sorted({r["rep"] for r in rows})
    print("records:", len(rows), "cells:", len(cells), "replays:", reps)
    for c in cells:
        for rp in (0, 1):
            n = sum(1 for r in rows if (r["k"], r["c"]) == c and r["rep"] == rp)
            assert n == 1, "cell %s rep %s has %d records (expected exactly 1)" % (c, rp, n)
    assert reps == [0, 1], "expected replays 0 and 1, got %s" % reps
    print("completeness check passed: one record per cell and per replay")

    M = {}  # (cell, rep) -> metrics
    params = {}
    for r in rows:
        M[((r["k"], r["c"]), r["rep"])] = metrics(r)
        params[(r["k"], r["c"])] = r["params"]
    names = list(next(iter(M.values())).keys())
    lower_better = {"loss_min", "loss_at_best_acc_epoch", "loss_last"}

    # official score stored in the log versus recomputed
    diff = max(abs(r["score"] - max(e["val_accuracy"] for e in r["epochs"])) for r in rows)
    print("max |stored score - recomputed max val acc| = %.4f (0.0005 expected from rounding)" % diff)

    print("\n=== STABILITY: noise and rank agreement between the two replays ===")
    res = {}
    for n in names:
        a = np.array([M[(c, reps[0])][n] for c in cells])
        b = np.array([M[(c, reps[1])][n] for c in cells])
        sd = np.abs(a - b) / math.sqrt(2)
        res[n] = (a, b, sd)
        print("%-20s mean std %.4f  median %.4f  max %.4f  | Spearman rep0 vs rep1 %.3f"
              % (n, sd.mean(), np.median(sd), sd.max(), spearman(a, b)))

    print("\n=== SELECTION: cell chosen by each score (global argmax over the %d cells) ===" % len(cells))
    print("(a different cell is a difference of selection, not an improvement)")
    for n in names:
        a, b, sd = res[n]
        sign = -1 if n in lower_better else 1
        out = []
        for lab, v in (("rep0", a), ("rep1", b), ("mean", (a + b) / 2)):
            i = int(np.argmax(sign * v))
            out.append("%s=%s" % (lab, cells[i]))
        print("%-20s argmax: %s" % (n, "  ".join(out)))

    print("\n=== Raw gaps and tolerance sensitivity (mean of the two replays) ===")
    for n in names:
        a, b, sd = res[n]
        m = (a + b) / 2
        sign = -1 if n in lower_better else 1
        order = np.argsort(-(sign * m))
        top = [(cells[i], round(float(m[i]), 4)) for i in order[:5]]
        gaps = [round(float(abs(m[order[0]] - m[order[j]])), 4) for j in range(1, 5)]
        print("%-24s top5 %s" % (n, top))
        print("%-24s gap best-to-j (j=2..5): %s" % ("", gaps))
        best = (sign * m).max()
        msd = sd.mean()
        for f in (0.5, 1.0, 2.0):
            close = [cells[i] for i in range(len(cells)) if (sign * m[i]) >= best - f * msd]
            print("%-24s within %.1f x mean std (%.4f): n=%d" % ("", f, msd, len(close)))

    print("\n=== Ties on the official (rounded) score inside one replay ===")
    for rp in reps:
        raw = [M[(c, rp)]["acc_max (official)"] for c in cells]
        for lab, sc in (("rounded to 3 decimals", [round(v, 3) for v in raw]), ("unrounded", raw)):
            best = max(sc)
            print("rep%s %-22s best %.4f shared by %d cell(s): %s"
                  % (rp, lab, best, sc.count(best), [cells[i] for i, v in enumerate(sc) if v == best]))

    print("\n=== Link with model size (Spearman with parameters, mean of replays) ===")
    p = [params[c] for c in cells]
    for n in names:
        a, b, _ = res[n]
        sign = -1 if n in lower_better else 1
        print("%-20s Spearman with params %.3f" % (n, spearman(sign * (a + b) / 2, p)))

    print("\n=== Reference: mean test accuracy of the full trainings (h0_train.jsonl) ===")
    try:
        T = [json.loads(l) for l in open(TRAIN) if l.strip()]
        print("keys of the first record:", sorted(T[0].keys()))
        tkey = next((k for k in ("test_accuracy", "test_acc", "test_accuracy_best")
                     if k in T[0] and isinstance(T[0][k], (int, float))), None)
        if tkey is None:
            print("no known test metric key found among test_accuracy, test_acc, test_accuracy_best.")
            print("paste the keys line above: the test metric will be named explicitly, not guessed")
        else:
            agg = {}
            for r in T:
                agg.setdefault((r["k"], r["c"]), []).append(r[tkey])
            ok = [c for c in cells if c in agg]
            tm = np.array([np.mean(agg[c]) for c in ok])
            print("test key used: %r, %d cells with a test value" % (tkey, len(ok)))
            for n in names:
                a, b, _ = res[n]
                sign = -1 if n in lower_better else 1
                m = np.array([sign * (a[cells.index(c)] + b[cells.index(c)]) / 2 for c in ok])
                print("%-20s Spearman with mean test %.3f" % (n, spearman(m, tm)))
    except FileNotFoundError:
        print("h0_train.jsonl not found")
    except (KeyError, IndexError) as e:
        print("could not read h0_train.jsonl:", repr(e))


if __name__ == "__main__":
    sys.exit(main())
