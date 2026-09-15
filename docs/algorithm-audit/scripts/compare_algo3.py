import random

def make_search_space(max_k=12, max_c_cap=6, seed=None):
    rng = random.Random(seed)
    space = set()
    for k in range(1, max_k+1):
        # pyramidal-ish shrinking c range, mimicking Fig.2 of the paper
        max_c = rng.randint(1, max_c_cap)
        for c in range(0, max_c+1):
            space.add((k, c))
    return space

def make_landscape(space, seed=None):
    rng = random.Random(seed)
    return {kc: rng.random() for kc in space}

# ---------- Version A: exact translation of the OFFICIAL code (search_process) ----------
def code_algorithm(space, f):
    k, c = 1, 0
    beta, gamma = 0, 0
    _k = 1
    max_val_acc = -1
    trace = []
    while 0 < int((2**-beta * k) // 1):
        _c = 0
        max_val_acc_increment = False
        confirmed_this_round = None
        while (_k, _c) in space:
            _max_val_acc = f[(_k, _c)]
            if _max_val_acc > max_val_acc:
                max_val_acc = _max_val_acc
                max_val_acc_increment = True
                confirmed_this_round = (_k, _c)   # mirrors the file write
            _c += 1
        if max_val_acc_increment:
            k, c = confirmed_this_round
        else:
            gamma = 1
        beta = beta + gamma
        _k = k + int((2**-beta * k) // 1)
        trace.append((k, c, max_val_acc))
    return (k, c), trace

# ---------- Version B: strict two-level pseudocode from the paper (Algorithm 3) ----------
def paper_algorithm(space, f):
    k, c = 1, 0
    beta, gamma = 0, 0
    _k = k
    f_kc = f.get((k, c), -1)  # f(k,c) of the confirmed solution
    trace = []
    while 0 < int((2**-beta * k) // 1):
        _c, c_star = 0, 0
        f_local_star = f.get((_k, 0), -1)  # f(k̄, c*) with c* initialized 0 (mirrors paper init c*<-0)
        while (_k, _c + 1) in space:
            if f[(_k, _c+1)] > f_local_star:
                c_star = _c + 1
                f_local_star = f[(_k, _c+1)]
            _c += 1
        if f_local_star > f_kc:
            k, c = _k, c_star
            f_kc = f_local_star
        else:
            gamma = 1
        beta = beta + gamma
        _k = k + int((2**-beta * k) // 1)
        trace.append((k, c, f_kc))
    return (k, c), trace

N_TRIALS = 2000
mismatches = []
for trial in range(N_TRIALS):
    space = make_search_space(max_k=random.randint(5, 15), max_c_cap=random.randint(2, 8), seed=trial)
    landscape = make_landscape(space, seed=trial * 7919 + 1)
    res_code, trace_code = code_algorithm(space, landscape)
    res_paper, trace_paper = paper_algorithm(space, landscape)
    if res_code != res_paper:
        mismatches.append((trial, res_code, res_paper))

print(f"Trials run: {N_TRIALS}")
print(f"Mismatches (code vs paper pseudocode): {len(mismatches)}")
for m in mismatches[:10]:
    print(m)
