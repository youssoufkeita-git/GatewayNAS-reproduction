"""H0 analysis at controlled model size (reads results only, never trains).

Usage (from scripts/):  python h0_size_analysis.py [--results ../results]
Reads h0_search.jsonl and h0_train.jsonl, prints Spearman correlations of the
search criteria with the mean test accuracy over the final trainings, on subsets
and with a partial correlation controlling for log(parameters).
"""
import argparse, json, os
import numpy as np


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def partial(a, b, z):
    ra, rb, rz = rank(a), rank(b), rank(z)
    res = lambda x: x - np.polyval(np.polyfit(rz, x, 1), rz)
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    a = ap.parse_args()
    S = load(os.path.join(a.results, "h0_search.jsonl"))
    T = load(os.path.join(a.results, "h0_train.jsonl"))
    keys = sorted({(r["k"], r["c"]) for r in T})
    g = lambda rows, k: [r for r in rows if (r["k"], r["c"]) == k]
    params = np.array([g(T, k)[0]["params"] for k in keys], float)
    off = np.array([np.mean([r["score"] for r in g(S, k)]) for k in keys])
    tse = np.array([-np.mean([r["epochs"][-1]["loss"] for r in g(S, k)]) for k in keys])
    test = np.array([np.mean([r["test_acc"] for r in g(T, k)]) for k in keys])
    sd = np.array([np.std([r["test_acc"] for r in g(T, k)], ddof=1) for k in keys])
    n_rep = sorted({len(g(T, k)) for k in keys})
    print(f"{len(keys)} candidates, trainings per candidate: {n_rep}")
    print(f"mean std of test accuracy across repeats: {sd.mean():.4f} (max {sd.max():.4f})")
    ks = np.array([k[0] for k in keys])
    subsets = [("all", np.ones(len(keys), bool)), ("k>=4", ks >= 4), ("params>=5000", params >= 5000)]
    print(f"\n{'subset':<14}{'n':>3}  {'official':>9}{'TSE E=1':>9}{'params':>9}")
    for name, m in subsets:
        print(f"{name:<14}{m.sum():>3}  {spearman(off[m], test[m]):>9.3f}{spearman(tse[m], test[m]):>9.3f}{spearman(params[m], test[m]):>9.3f}")
    lp = np.log(params)
    print("\npartial Spearman with test, controlling log(params), all candidates:")
    print(f"  official {partial(off, test, lp):.3f}   TSE E=1 {partial(tse, test, lp):.3f}")
    print(f"TSE E=1 vs params: {spearman(tse, params):.3f}")
    top = lambda s: [(keys[i], round(float(test[i]), 4)) for i in np.argsort(-s)[:3]]
    print("\ntop 3 by official:", top(off))
    print("top 3 by TSE E=1:", top(tse))
    print("top 3 by params :", top(params))
    print("top 3 by test   :", top(test))
    m = ks >= 4
    print(f"test range for k>=4: {test[m].min():.4f} to {test[m].max():.4f}")


if __name__ == "__main__":
    main()
