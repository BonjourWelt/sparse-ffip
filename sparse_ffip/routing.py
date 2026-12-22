"""Place non-chain products on free lanes to prune operand and result selectors."""

from collections import defaultdict
from math import exp
from random import Random


def ports(c, banks, tok, p):
    if not tok:
        return []
    op, i = tok
    if op == "xy":
        u, v = c.pairs[i]
        return [(("x", p), u), (("y", p), v), (("z", 0), p)]
    d = c.singles[i] if op == "single" else c.duals[i]
    used = [(("b", banks[d["column"]]), p)]
    if op == "single":
        used.append((("x", p), d["input_index"]))
    elif d["seed"]:
        used.extend([(("x", p), d["input_u"]), (("y", p), d["input_v"])])
    return used


def muxes(c, banks, slots):
    links = defaultdict(set)
    for row in slots:
        for p, tok in enumerate(row):
            for bus, sel in ports(c, banks, tok, p):
                links[bus].add(sel)
    return {k: sorted(v) for k, v in links.items()}


def cost(k, n, bits):
    w = {"x": bits, "y": bits, "b": 2 * bits + 3, "z": 2 * bits + 1}[k]
    if n <= 1:
        return 0
    return w * (n - 1 + 0.9 * ((n - 1) // 4) + 0.75 * ((n - 1) // 8))


def optimize(c, banks, slots, bits, seed=0, steps=40000):
    rng = Random(seed)
    p = len(slots[0])
    rows = [r.copy() for r in slots]
    free = []
    singles = defaultdict(list)
    links = defaultdict(dict)
    cache = {}

    def get(t, i):
        tok = rows[t][i]
        key = (i, tok)
        if key not in cache:
            cache[key] = ports(c, banks, tok, i)
        return cache[key]

    costs = {k: [cost(k, n, bits) for n in range(max(c.m, p) + 1)] for k in "xybz"}

    def adjust(t, i, diff):
        delta = 0
        for bus, src in get(t, i):
            z = links[bus]
            n = len(z)
            v = z.get(src, 0) + diff
            if v:
                z[src] = v
            else:
                del z[src]
            if len(z) != n:
                a = costs[bus[0]]
                delta += a[len(z)] - a[n]
        return delta

    score = 0
    # Track each single by its bank and issue slot. Only the lane changes.
    at = {}
    for t, row in enumerate(rows):
        movable = []
        for i, tok in enumerate(row):
            if not tok or tok[0] != "dual":
                movable.append(i)
            if tok and tok[0] == "single":
                b = banks[c.singles[tok[1]]["column"]]
                singles[b].append(t)
                at[b, t] = i
            score += adjust(t, i, 1)
        if len(movable) >= 2:
            free.append((t, movable))
    swaps = [(b, ts) for b, ts in singles.items() if len(ts) > 1]
    best = score
    result = [r.copy() for r in rows]
    if not free and not swaps:
        return result

    def exchange(t, i, s, j):
        v = adjust(t, i, -1) + adjust(s, j, -1)
        rows[t][i], rows[s][j] = rows[s][j], rows[t][i]
        return v + adjust(t, i, 1) + adjust(s, j, 1)

    for step in range(steps):
        if swaps and (not free or rng.random() < 0.4):
            b, ts = rng.choice(swaps)
            t, s = rng.sample(ts, 2)
            i = at[b, t]
            j = at[b, s]
            if i == j:
                continue
        else:
            t, ids = rng.choice(free)
            s = t
            i, j = rng.sample(ids, 2)
        if rows[t][i] == rows[s][j]:
            continue
        delta = exchange(t, i, s, j)
        if delta > 0 and rng.random() > exp(
            -delta / (10.5 * (1 - step / steps) ** 2 + 0.15)
        ):
            exchange(t, i, s, j)
            continue
        if s == t:
            for idx in (i, j):
                tok = rows[t][idx]
                if tok and tok[0] == "single":
                    at[banks[c.singles[tok[1]]["column"]], t] = idx
        score += delta
        if score < best - 0.01:
            best = score
            result = [r.copy() for r in rows]
    return result
