"""Lower fixed integer weights into mixed products and residual direct products."""

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class Layer:
    m: int
    n: int
    folded_bias: np.ndarray
    pairs: tuple
    duals: tuple
    singles: tuple
    shift: int
    relu: bool

    @property
    def work(self):
        return len(self.pairs) + len(self.duals) + len(self.singles)


def match(w, method):
    mask = (w != 0).astype(np.int64)
    overlap = mask @ mask.T
    edges = sorted(
        (1 - int(overlap[i, j]), int(i), int(j))
        for i, j in zip(*np.where(np.triu(overlap, 1) > 1))
    )
    if method == "maximum":
        graph = nx.Graph()
        graph.add_weighted_edges_from((i, j, -cost) for cost, i, j in edges)
        return tuple(
            sorted((min(i, j), max(i, j)) for i, j in nx.max_weight_matching(graph))
        )
    if method != "greedy":
        raise ValueError("Expected maximum or greedy matching")
    taken = set()
    pairs = []
    for _, i, j in edges:
        if i not in taken and j not in taken:
            taken.update([i, j])
            pairs.append((i, j))
    return tuple(sorted(pairs))


def lower(spec, bits, method, hidden):
    if not isinstance(spec, dict) or set(spec) - {"weights", "bias", "shift"}:
        raise ValueError("Layer keys: weights, bias, shift")
    w = np.asarray(spec.get("weights"))
    if w.ndim != 2 or not min(w.shape) or w.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty rectangular integer weight matrix")
    m, n = w.shape
    bias = np.asarray(spec.get("bias", [0] * n))
    shift = spec.get("shift")
    if (
        bias.shape != (n,)
        or bias.dtype.kind not in "iu"
        or int(bias.min()) < -(1 << 31)
        or int(bias.max()) >= 1 << 31
    ):
        raise ValueError("Expected one signed 32-bit bias per column")
    if type(shift) != int or not 1 <= shift <= 30:
        raise ValueError("shift must be an integer in [1,30]")
    limit = 1 << max(bits - 1, 7)
    if int(w.min()) < -limit or int(w.max()) >= limit:
        raise ValueError(f"Weights must be in [{-limit},{limit - 1}]")
    folded = bias.astype(np.int64)
    pairs = match(w, method)
    residual = w != 0
    duals = []
    segment = -1
    for cid, (u, v) in enumerate(pairs):
        for index, j in enumerate(np.flatnonzero(residual[u] & residual[v]).tolist()):
            level = index % 4
            if level == 0:
                segment += 1
                prev_a = prev_b = 0
            a, b = int(w[u, j]), int(w[v, j])
            duals.append(
                {
                    "dual_index": len(duals),
                    "segment_index": segment,
                    "correction_index": cid,
                    "level": level,
                    "input_u": u,
                    "input_v": v,
                    "column": j,
                    "a": a,
                    "b": b,
                    "delta_a": a - prev_a,
                    "delta_b": b - prev_b,
                    "seed": level == 0,
                }
            )
            folded[j] -= a * b
            residual[u, j] = residual[v, j] = False
            prev_a, prev_b = a, b
    singles = tuple(
        {"single_index": h, "input_index": i, "column": j, "weight": int(w[i, j])}
        for h, (j, i) in enumerate(np.argwhere(residual.T).tolist())
    )
    return Layer(m, n, folded, pairs, tuple(duals), singles, shift, hidden)
