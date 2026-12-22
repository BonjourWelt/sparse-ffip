"""Balance accumulator banks and issue corrections before dependent chains."""

from collections import Counter, defaultdict
from dataclasses import replace
from math import ceil
from random import Random


def map_columns(c, width):
    # At least eight addresses per bank, large columns first, lightest bank first.
    load = Counter(d["column"] for d in c.duals + c.singles)
    bins = [[] for _ in range(width)]
    weight = [0] * width
    for col in sorted(range(c.n), key=lambda j: -load[j]):
        b = min(
            (b for b in range(width) if len(bins[b]) < max(8, ceil(c.n / width))),
            key=lambda b: (weight[b], len(bins[b]), b),
        )
        bins[b].append(col)
        weight[b] += load[col]
    # Minimize the sum of squared loads by exchanges, without increasing depth.
    while True:
        best = (0,)
        for a in range(width):
            for b in range(width):
                gap = weight[a] - weight[b]
                if gap < 2:
                    continue
                for i in bins[a]:
                    for j in bins[b]:
                        d = load[i] - load[j]
                        if d * (gap - d) > best[0]:
                            best = (d * (gap - d), a, b, i, j, d)
        if not best[0]:
            break
        _, a, b, i, j, d = best
        bins[a].remove(i)
        bins[b].remove(j)
        bins[a].append(j)
        bins[b].append(i)
        weight[a] -= d
        weight[b] += d
    return [next(b for b in range(width) if j in bins[b]) for j in range(c.n)]


def correction_first(c, banks, seed, limit, width=8):
    # Issue one correction per cycle in randomized pair order, then launch
    # eligible segments as soon as bank reservations permit.
    rng = Random(seed)
    order = list(range(len(c.pairs)))
    if seed:
        rng.shuffle(order)
    if limit < len(order):
        return
    ready = {cid: (t + 4) for t, cid in enumerate(order)}
    groups = defaultdict(list)
    for d in c.duals:
        groups[d["segment_index"]].append(d)
    pending = list(groups.values())
    rng.shuffle(pending)
    pending.sort(key=lambda g: -len(g))
    slots = [[None] * width for _ in range(limit)]
    busy = [set() for _ in slots]
    for t in range(4, limit):
        for col in range(0, width, 4):
            for h, g in enumerate(pending):
                if col + len(g) > width:
                    continue
                if ready[g[0]["correction_index"]] > t or t + len(g) > limit:
                    continue
                if any(
                    banks[d["column"]] in busy[t + k]
                    or (t + k < len(order) and len(busy[t + k]) >= width - 1)
                    for k, d in enumerate(g)
                ):
                    continue
                for k, d in enumerate(g):
                    assert slots[t + k][col + k] is None
                    slots[t + k][col + k] = ("dual", d["dual_index"])
                    busy[t + k].add(banks[d["column"]])
                pending.pop(h)
                break
        if not pending:
            break
    if pending:
        return
    singles = [[] for _ in range(width)]
    for d in c.singles:
        singles[banks[d["column"]]].append(d["single_index"])
    # Reserve a free PE for each early correction. Each other free PE
    # can then serve one of the remaining active banks in that cycle.
    cap = [
        sum(b not in cycle for cycle in busy) - len(singles[b]) for b in range(width)
    ]
    if min(cap) < 0:
        return
    owners = defaultdict(list)

    def assign(t, seen):
        for b in sorted(range(width), key=lambda b: len(owners[b]) - cap[b]):
            if b in seen or b in busy[t]:
                continue
            seen.add(b)
            if len(owners[b]) < cap[b]:
                owners[b].append(t)
                return True
            for i, old in enumerate(owners[b]):
                if assign(old, seen):
                    owners[b][i] = t
                    return True
        return False

    for t in range(len(order)):
        if not assign(t, set()):
            return
    for b, ts in owners.items():
        for t in ts:
            busy[t].add(b)
    for b, ids in enumerate(singles):
        free = [t for t in range(limit) if b not in busy[t]]
        assert len(free) >= len(ids)
        for t, i in zip(free, ids):
            pe = b if slots[t][b] is None else slots[t].index(None)
            slots[t][pe] = ("single", i)
    for t, cid in enumerate(order):
        slots[t][slots[t].index(None)] = ("xy", cid)

    return slots


def shorten(c, width):
    if width >= 4:
        return c
    ds = []
    seg = -1
    for d in c.duals:
        level = d["level"] % width
        if not level:
            seg += 1
        ds.append(
            dict(
                d,
                segment_index=seg,
                level=level,
                seed=int(level == 0),
                delta_a=d["delta_a"] if level else d["a"],
                delta_b=d["delta_b"] if level else d["b"],
            )
        )
    return replace(c, duals=tuple(ds))


def schedule(c, p, trials):
    c = shorten(c, p)
    banks = map_columns(c, p)
    peak = max(
        Counter(banks[d["column"]] for d in c.duals + c.singles).values(), default=0
    )
    m = len(c.singles) + len(c.duals) + len(c.pairs)
    segments = Counter(d["segment_index"] for d in c.duals)
    lower = max(ceil(m / p), peak, len(c.pairs) + 4 if c.pairs else 2)
    for length in range(1, min(4, p) + 1):
        chains = (p + 4 - length) // 4
        num = sum(size >= length for size in segments.values())
        if num:
            lower = max(lower, 3 + length + ceil(num / chains))
    for ii in range(lower, lower + 128):
        for seed in range(trials):
            slots = correction_first(c, banks, seed, ii, p)
            if slots:
                return ii, seed, banks, slots, c
    raise ValueError(f"No schedule within search budget for {p} lanes")
