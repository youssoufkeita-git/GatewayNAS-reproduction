import random

def make_search_space(max_k=12, max_c_cap=6, seed=None):
    rng = random.Random(seed)
    space = set()
    for k in range(1, max_k+1):
        max_c = rng.randint(1, max_c_cap)
        for c in range(0, max_c+1):
            space.add((k, c))
    return space

def make_landscape(space, seed=None):
    rng = random.Random(seed)
    return {kc: rng.random() for kc in space}

def code_algorithm(space, f):
    k, c = 1, 0
    beta, gamma = 0, 0
    _k = 1
    max_val_acc = -1
    while 0 < int((2**-beta * k) // 1):
        _c = 0
        max_val_acc_increment = False
        confirmed_this_round = None
        while (_k, _c) in space:
            _max_val_acc = f[(_k, _c)]
            if _max_val_acc > max_val_acc:
                max_val_acc = _max_val_acc
                max_val_acc_increment = True
                confirmed_this_round = (_k, _c)
            _c += 1
        if max_val_acc_increment:
            k, c = confirmed_this_round
        else:
            gamma = 1
        beta = beta + gamma
        _k = k + int((2**-beta * k) // 1)
    return (k, c)

def generic_two_level(space, f, c_start_at_1, seed_with_real_f10):
    k, c = 1, 0
    beta, gamma = 0, 0
    _k = k
    f_kc = f.get((1, 0), float('-inf')) if seed_with_real_f10 else float('-inf')
    while 0 < int((2**-beta * k) // 1):
        c_star = 0
        f_c_star = f.get((_k, 0), float('-inf')) if not c_start_at_1 else float('-inf')
        _c_range_start = 1 if c_start_at_1 else 1  # loop always increments from _c=0 checking _c+1 OR from _c=0 checking _c
        _c = 0
        while (_k, _c + (0 if not c_start_at_1 else 1)) in space if False else None:
            pass
        # explicit loop respecting c_start_at_1
        _c = 0
        if c_start_at_1:
            while (_k, _c + 1) in space:
                val = f[(_k, _c + 1)]
                if val > f_c_star:
                    c_star = _c + 1
                    f_c_star = val
                _c += 1
        else:
            while (_k, _c) in space:
                val = f[(_k, _c)]
                if val > f_c_star:
                    c_star = _c
                    f_c_star = val
                _c += 1
        if f_c_star > f_kc:
            k, c = _k, c_star
            f_kc = f_c_star
        else:
            gamma = 1
        beta = beta + gamma
        _k = k + int((2**-beta * k) // 1)
    return (k, c)

N = 3000
configs = [
    ("c=1, sentinel=-inf", True, False),
    ("c=1, sentinel=f(1,0)", True, True),
    ("c=0, sentinel=-inf", False, False),
    ("c=0, sentinel=f(1,0)", False, True),
]

results = {name: 0 for name, _, _ in configs}
for trial in range(N):
    space = make_search_space(max_k=random.randint(5, 15), max_c_cap=random.randint(2, 8), seed=trial)
    landscape = make_landscape(space, seed=trial * 7919 + 1)
    r_code = code_algorithm(space, landscape)
    for name, c1, seedf in configs:
        r = generic_two_level(space, landscape, c1, seedf)
        if r != r_code:
            results[name] += 1

print(f"Trials: {N}\n")
for name, cnt in results.items():
    print(f"{name:30s} mismatches vs code = {cnt} ({100*cnt/N:.1f}%)")
