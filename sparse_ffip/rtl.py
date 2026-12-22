"""Static port lists, bounded sums and split ROM fields for the sparse FFIP datapath."""

import json
from math import ceil

from .routing import muxes


def generate(path, k, c, banks, slots, bits):
    # One guard bit for unsigned hidden activations, one for the sum.
    pre = bits + 2
    product = 2 * pre
    correction = 2 * (bits + 1)
    ii = len(slots)
    P = len(slots[0])
    groups = [[j for j in range(c.n) if banks[j] == b] for b in range(P)]
    links = muxes(c, banks, slots)
    size = ii.bit_length()
    # Each field is fetched once, when its pipeline stage needs it.
    commands = {s: [0] * ii for s in "iad"}
    widths = {s: 0 for s in commands}
    layout = []

    def field(name, stage, values, n):
        assert n > 0 and len(values) == ii
        low = widths[stage]
        for t, v in enumerate(values):
            assert 0 <= v < 2**n
            commands[stage][t] |= int(v) << low
        layout.append((name, stage, low, n))
        widths[stage] += n
        return f"{stage}[{low}+: {n}]"

    def mux(name, stage, values, signal, n):
        choices = sorted({x for x in values if x is not None})
        if not choices:
            return f"{n}'sd0"
        if len(choices) == 1:
            return signal(choices[0])
        addr = field(
            name,
            stage,
            [choices.index(x) if x is not None else 0 for x in values],
            (len(choices) - 1).bit_length(),
        )
        lines.append(f" wire signed [{n - 1}:0] {name}_pool[0:{len(choices) - 1}];")
        for h, x in enumerate(choices):
            lines.append(f" assign {name}_pool[{h}]={signal(x)};")
        return f"{name}_pool[{addr}]"

    prog = []
    bank_ops = [[None] * ii for _ in range(P)]
    corr = [None] * ii
    seen = set()
    for t, row in enumerate(slots):
        pcs = []
        for p, tok in enumerate(row):
            mode = da = db = cid = 0
            u = v = None
            if tok:
                op, h = tok
                if op == "xy":
                    mode = 2
                    u, v = c.pairs[h]
                    assert corr[t] is None
                    corr[t] = (p, h)
                else:
                    if op == "single":
                        d = c.singles[h]
                        mode = 1
                        u = d["input_index"]
                        da = d["weight"]
                    else:
                        d = c.duals[h]
                        mode = 3
                        cid = d["correction_index"]
                        assert d["level"] == p % 4
                        if d["seed"]:
                            u = d["input_u"]
                            v = d["input_v"]
                        da = d["delta_a"]
                        db = d["delta_b"]
                    j = d["column"]
                    b = banks[j]
                    assert bank_ops[b][t] is None
                    bank_ops[b][t] = (p, j, j not in seen)
                    seen.add(j)
            pcs.append((mode, u, v, da & ((1 << pre) - 1), db & ((1 << pre) - 1), cid))
        prog.append(pcs)
    lines = []
    for p in range(P):
        mode, u, v, da, db, ids = [list(col) for col in zip(*(row[p] for row in prog))]
        sx = mux(f"x{p}", "i", u, lambda j: f"x[{bits * j}+:{bits}]", bits)
        sy = mux(f"y{p}", "i", v, lambda j: f"x[{bits * j}+:{bits}]", bits)
        ma = field(f"mode{p}", "a", mode, 2)
        wa = field(f"da{p}", "a", da, pre)
        wb = field(f"db{p}", "a", db, pre)
        if not p % 4:
            index = field(f"fix{p}", "a", ids, max(1, (len(c.pairs) - 1).bit_length()))
            fix = f"xy[{index}]"
        else:
            fix = f"f{p - 1}"
        du = f"u{p - 1}" if p % 4 else f"lx{p}"
        dv = f"v{p - 1}" if p % 4 else f"rx{p}"
        cast = "$signed" if k == 1 else "$unsigned"
        lines.append(f"""
 reg signed [{bits}:0] lx{p},rx{p};
 reg signed [{pre - 1}:0] u{p},v{p};
 reg signed [{correction - 1}:0] f{p},ff{p};
 (* use_dsp="yes" *) reg signed [{product - 1}:0] prod{p};
 reg signed [{product - 1}:0] z{p};
 wire [1:0] mode{p}={ma};
 always @(posedge clk) if(go) begin
   lx{p}<={cast}({sx}); rx{p}<={cast}({sy});
   u{p}<=mode{p}==3 ? {du}+$signed({wb}) : lx{p};
   v{p}<=mode{p}==3 ? {dv}+$signed({wa}) : (mode{p}==2 ? rx{p} : $signed({wa}));
   f{p}<=mode{p}==3 ? {fix} : {correction}'sd0;
   prod{p}<=u{p}*v{p}; ff{p}<=f{p};
   z{p}<=prod{p}-ff{p};
 end""")
    if c.pairs:
        xydata = mux(
            "xydata",
            "d",
            [z[0] if z else None for z in corr],
            lambda i: f"z{i}[{correction - 1}:0]",
            correction,
        )
        xya = field(
            "xyaddr",
            "d",
            [z[1] if z else 0 for z in corr],
            max(1, (len(c.pairs) - 1).bit_length()),
        )
        xyw = field("xywrite", "d", [int(bool(z)) for z in corr], 1)
        lines.append(
            f" always @(posedge clk) if(go && valid[4] && {xyw}) xy[{xya}]<={xydata};"
        )
    # Conservative bounds include every accumulator prefix, for every representable input.
    lo, hi = (
        (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if k == 1 else (0, (1 << bits) - 1)
    )
    bias = [int(z) + (1 << (c.shift - 1)) for z in c.folded_bias]
    bounds = [[v, v] for v in bias]
    initial = [r[:] for r in bounds]
    for row in slots:
        for tok in row:
            if not tok or tok[0] == "xy":
                continue
            kind, h = tok
            if kind == "single":
                d = c.singles[h]
                v = d["weight"]
                values = [lo * v, hi * v]
            else:
                d = c.duals[h]
                a, b = d["a"], d["b"]
                values = [a * x + b * y + a * b for x in (lo, hi) for y in (lo, hi)]
            j = d["column"]
            initial[j][0] += min(values)
            initial[j][1] += max(values)
            bounds[j][0] = min(bounds[j][0], initial[j][0])
            bounds[j][1] = max(bounds[j][1], initial[j][1])
    for j, v in enumerate(bias):
        if j not in seen:
            lines.append(
                f" always @(posedge clk) if(go && emit) dout[{bits * j}+:{bits}]<=quant({v});"
            )
    if any(mn < -(1 << 31) or mx >= 1 << 31 for mn, mx in bounds):
        raise ValueError("Accumulator exceeds signed 32-bit range")
    accbits = []
    for b, ops in enumerate(bank_ops):
        cols = [j for j in groups[b] if j in seen]
        if not cols:
            continue
        n = next(
            nbits
            for nbits in range(2, 33)
            if all(
                -(2 ** (nbits - 1)) <= bounds[j][0] <= bounds[j][1] < 2 ** (nbits - 1)
                for j in cols
            )
        )
        accbits.append((n, len(cols)))
        z = mux(
            f"write{b}",
            "d",
            [z[0] if z else None for z in ops],
            lambda p: f"z{p}",
            product,
        )
        write = field(f"wr{b}", "d", [int(bool(z)) for z in ops], 1)
        first = field(f"first{b}", "d", [int(z[2]) if z else 0 for z in ops], 1)
        addr = field(
            f"addr{b}",
            "d",
            [cols.index(z[1]) if z else 0 for z in ops],
            max(1, (len(cols) - 1).bit_length()),
        )
        if len(cols) > 1:
            last = {
                j: max(t for t, z in enumerate(ops) if z and z[1] == j) for j in cols
            }
            final = field(
                f"last{b}",
                "d",
                [int(bool(z) and last[z[1]] == t) for t, z in enumerate(ops)],
                1,
            )
            lines.append(f"""
 wire signed [{product - 1}:0] inc{b}={z};
 reg signed [{n - 1}:0] acc{b}[0:{len(cols) - 1}];
 wire signed [{n - 1}:0] init{b}[0:{len(cols) - 1}];
 wire signed [{n - 1}:0] base{b}={first} ? init{b}[{addr}] : acc{b}[{addr}];
 wire signed [{n - 1}:0] sum{b}=base{b}+inc{b};
 wire [{bits - 1}:0] done{b}=quant(sum{b});
 always @(posedge clk) if(go && valid[4] && {write}) acc{b}[{addr}]<=sum{b};""")
            for h, j in enumerate(cols):
                lines.append(f""" assign init{b}[{h}]={bias[j]};
 reg [{bits - 1}:0] held{j};
 always @(posedge clk) if(go) begin
   if(valid[4] && {final} && ({addr}=={h})) held{j}<=done{b};
   if(emit) dout[{bits * j}+:{bits}]<=held{j};
 end""")
            continue
        lines.append(f"""
 wire signed [{product - 1}:0] inc{b}={z};
 reg signed [{n - 1}:0] acc{b}[0:{len(cols) - 1}];
 wire signed [{n - 1}:0] init{b}[0:{len(cols) - 1}];
 wire signed [{n - 1}:0] base{b}={first} ? init{b}[{addr}] : acc{b}[{addr}];
 always @(posedge clk) if(go && valid[4] && {write}) acc{b}[{addr}]<=base{b}+inc{b};""")
        for h, j in enumerate(cols):
            lines.append(f" assign init{b}[{h}]={bias[j]};")
            lines.append(
                f" always @(posedge clk) if(go && emit) dout[{bits * j}+:{bits}]<=quant($signed(acc{b}[{h}]));"
            )
    decl = []
    for s in "iad":
        width = widths[s] = max(1, widths[s])
        index = {"i": "slot", "a": "t1", "d": "t4"}[s]
        (path / f"l{k}_{s}.mem").write_text(
            "".join(f"{v:0{ceil(width / 4)}x}\n" for v in commands[s])
        )
        decl.append(f""" (* rom_style="distributed" *) reg [{width - 1}:0] rom{s}[0:II-1];
 reg [{width - 1}:0] {s};
 initial $readmemh("l{k}_{s}.mem",rom{s});
 always @(posedge clk) if(go) {s}<=rom{s}[{index}];""")
    top = f"""
module layer{k}(input clk,rst_n,iv,ordy,input [{bits * c.m - 1}:0] din,
 output ir,output reg ov,output reg [{bits * c.n - 1}:0] dout);
 localparam integer II={ii};
 reg [{size - 1}:0] slot,t1,t2,t3,t4;
 reg [{bits * c.m - 1}:0] x;
 reg [5:0] ending;
 reg [4:0] valid;
 wire emit=ending[5];
 wire go=(!ov || ordy || !emit);
 assign ir=rst_n && (slot==0) && go;
 wire active=(slot!=0)||iv;
 always @(posedge clk) begin
   if(!rst_n) begin slot<=0; ov<=0; ending<=0; valid<=0; end
   else if(go) begin
     if(!ov||ordy) ov<=emit;
     if(ir&&iv) x<=din;
     if(active) slot<=slot==II-1 ? 0 : slot+1'b1;
     ending<={{ending[4:0],active && slot==II-1}};
     valid<={{valid[3:0],active}};
   end
   if(go) begin t1<=slot;t2<=t1;t3<=t2;t4<=t3; end
 end
 reg signed [{correction - 1}:0] xy[0:{max(0, len(c.pairs) - 1)}];
 function automatic [{bits - 1}:0] quant(input signed [31:0] value);
   reg signed [31:0] q;
   begin
    q=value >>> {c.shift};
    quant=q<{0 if c.relu else -(1 << (bits - 1))} ? {0 if c.relu else 1 << (bits - 1)} : (q>{(1 << bits) - 1 if c.relu else (1 << (bits - 1)) - 1} ? {(1 << bits) - 1 if c.relu else (1 << (bits - 1)) - 1} : q[{bits - 1}:0]);
   end
 endfunction
"""
    meta = {
        "banks": banks,
        "pairs": c.pairs,
        "slots": slots,
        "layout": layout,
        "fields": widths,
        "bounds": bounds,
        "accbits": accbits,
    }
    (path / f"l{k}.json").write_text(json.dumps(meta))
    stats = {
        "rom": sum(widths.values()) * ii,
        "acc": sum(w * num for w, num in accbits),
        "inputs": sum(len(v) for (kind, i), v in links.items() if kind in ("x", "y")),
        "result": sum(len(v) for (kind, i), v in links.items() if kind in ("b", "z")),
    }
    return top + "\n".join(decl + lines) + "\nendmodule\n", stats
