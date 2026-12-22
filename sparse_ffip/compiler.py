"""Allocate lanes, validate schedules and emit a streaming network."""

import itertools
import json
from collections import Counter
from functools import lru_cache
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

from .layer import lower
from .routing import optimize
from .rtl import generate
from .schedule import schedule


def allocate(layers, budget, trials):
    """Minimize bottleneck II, then summed II over the schedules found."""
    if budget < len(layers):
        raise ValueError("Need at least one lane per layer")
    if len(layers) == 1:
        return [budget]

    @lru_cache(None)
    def interval(k, p):
        return schedule(layers[k], p, trials)[0]

    # Start from a feasible allocation. Prune widths whose arithmetic lower
    # bound already exceeds the incumbent bottleneck.
    initial = [1] * len(layers)
    for _ in range(budget - len(layers)):
        i = max(range(len(layers)), key=lambda j: layers[j].work / initial[j])
        initial[i] += 1
    cap = max(interval(k, p) for k, p in enumerate(initial))
    minimum = [max(1, ceil(c.work / cap)) for c in layers]
    extra = budget - sum(minimum)
    choices = []
    for k, lo in enumerate(minimum):
        choices.append(
            [
                (p, interval(k, p))
                for p in range(lo, lo + extra + 1)
                if interval(k, p) <= cap
            ]
        )
    # For a target II, taking the narrowest feasible layer is sufficient
    # to decide feasibility under an upper bound on total lane count.
    target = next(
        t
        for t in sorted({ii for opts in choices for _, ii in opts})
        if sum(
            min((p for p, ii in opts if ii <= t), default=budget + 1)
            for opts in choices
        )
        <= budget
    )
    states = {0: (0, ())}
    for opts in choices:
        new = {}
        for used, (total, widths) in states.items():
            for p, ii in opts:
                if ii > target or used + p > budget:
                    continue
                candidate = (total + ii, widths + (p,))
                if used + p not in new or candidate < new[used + p]:
                    new[used + p] = candidate
        states = new
    return min(states.values())[1]


def validate(c, banks, slots):
    expected = Counter(
        (kind, i)
        for kind, items in [("dual", c.duals), ("single", c.singles), ("xy", c.pairs)]
        for i in range(len(items))
    )
    if Counter(tok for row in slots for tok in row if tok) != expected:
        raise RuntimeError("Incomplete or duplicate schedule")
    ready = {}
    for t, row in enumerate(slots):
        writes = set()
        for p, tok in enumerate(row):
            if not tok:
                continue
            kind, h = tok
            if kind == "xy":
                if t != len(ready):
                    raise RuntimeError("Nonconsecutive correction issue")
                ready[h] = t + 4
                continue
            op = (c.duals if kind == "dual" else c.singles)[h]
            bank = banks[op["column"]]
            if bank in writes:
                raise RuntimeError("Conflicting accumulator writes")
            writes.add(bank)
            if kind == "dual":
                if ready.get(op["correction_index"], len(slots)) > t:
                    raise RuntimeError("Late correction")
                if p % 4 != op["level"] or (
                    op["level"] and slots[t - 1][p - 1] != ("dual", h - 1)
                ):
                    raise RuntimeError("Broken difference chain")


def wrapper(layers, bits):
    lines = [
        f"module kernel(input clk,rst_n,iv,ordy,input [{bits * layers[0].m - 1}:0] din, output ir,ov,output [{bits * layers[-1].n - 1}:0] dout);"
    ]
    x, v, r = "din", "iv", "ir"
    for k, c in enumerate(layers, 1):
        y, valid, ready = "dout", "ov", "ordy"
        if k < len(layers):
            y, valid, ready = f"x{k}", f"v{k}", f"r{k}"
            lines.append(f"wire [{bits * c.n - 1}:0] {y}; wire {valid},{ready};")
        lines.append(f"layer{k} L{k}(clk,rst_n,{v},{ready},{x},{r},{valid},{y});")
        x, v, r = y, valid, ready
    return "\n".join(lines + ["endmodule", ""])


def compile_model(
    model, output, *, matching="maximum", lanes=8, budget=None, trials=16, steps=40000
):
    if (
        not isinstance(model, dict)
        or set(model) - {"bits", "layers"}
        or not isinstance(model.get("layers"), list)
        or not model["layers"]
    ):
        raise ValueError("Expected a nonempty layers array and optional bits")
    bits = model.get("bits", 7)
    if type(bits) != int or bits not in (7, 10):
        raise ValueError("bits must be 7 or 10")
    if (
        any(
            type(x) != int or x < 1
            for x in [lanes, trials] + ([] if budget is None else [budget])
        )
        or type(steps) != int
        or steps < 0
    ):
        raise ValueError("Lane counts and trials must be positive, steps nonnegative")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    specs = model["layers"]
    layers = [lower(s, bits, matching, k < len(specs) - 1) for k, s in enumerate(specs)]
    if any(a.n != b.m for a, b in itertools.pairwise(layers)):
        raise ValueError("Adjacent layer dimensions disagree")
    widths = (
        [lanes] * len(layers) if budget is None else allocate(layers, budget, trials)
    )
    text = wrapper(layers, bits)
    info = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)
        for k, (c, p) in enumerate(zip(layers, widths), 1):
            ii, seed, banks, slots, c = schedule(c, p, trials)
            slots = optimize(c, banks, slots, bits, steps=steps)
            validate(c, banks, slots)
            rtl, stats = generate(path, k, c, banks, slots, bits)
            text += rtl
            info.append(
                dict(
                    input_size=c.m,
                    outputs=c.n,
                    lanes=p,
                    interval=ii,
                    seed=seed,
                    multiplications=c.work,
                    **stats,
                )
            )
        summary = {
            "bits": bits,
            "matching": matching,
            "interval": max(r["interval"] for r in info),
            "layers": info,
        }
        (path / "kernel.sv").write_text(text, encoding="utf-8")
        (path / "manifest.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        path.rename(output)
    return summary
