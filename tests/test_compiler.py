"""Generate all stimuli at runtime. No model or build artifacts are required."""

import itertools
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sparse_ffip.compiler import compile_model
from sparse_ffip.layer import match


class CompilerTests(unittest.TestCase):
    def test_matching(self):
        w = np.zeros((4, 13), dtype=int)
        for i, (start, end) in enumerate([(0, 4), (0, 9), (4, 13), (9, 13)]):
            w[i, start:end] = 1
        self.assertEqual(match(w, "greedy"), ((1, 2),))
        self.assertEqual(match(w, "maximum"), ((0, 1), (2, 3)))

    def test_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "build"
            for layer in (
                {"weights": [[1.5]], "shift": 1},
                {"weights": [[1]], "shift": 0},
                {"weights": [[128]], "shift": 1},
            ):
                with self.assertRaises(ValueError):
                    compile_model({"layers": [layer]}, out)
                self.assertFalse(out.exists())

    @unittest.skipUnless(
        shutil.which("iverilog") and shutil.which("vvp"), "Icarus Verilog required"
    )
    def test_rtl(self):
        for bits, dims, width, density in [
            (7, [9, 13, 5], 8, 0.7),
            (10, [8, 11], 2, 0.8),
            (7, [3, 4], 1, 0),
            (10, [5, 7, 3], None, 0.9),
            (7, [1, 1], 8, 1),
            (7, [6, 9], 1, 1),
            (10, [48, 64], 8, 0.5),
            (7, [16, 64, 32, 32, 5], 8, 0.25),
        ]:
            with (
                self.subTest(bits=bits, dims=dims, width=width),
                tempfile.TemporaryDirectory() as tmp,
            ):
                simulate(Path(tmp) / "rtl", bits, dims, width, density)


def pack(x, bits):
    return sum(
        (int(value) & ((1 << bits) - 1)) << (bits * i) for i, value in enumerate(x)
    )


def simulate(out, bits, dims, width, density):
    rng = np.random.default_rng(42)
    limit = 1 << (bits - 1)
    x = rng.integers(-limit, limit, (32, dims[0]))
    x[0], x[1], x[2] = -limit, limit - 1, 0
    y = x
    layers = []
    for k, (m, n) in enumerate(itertools.pairwise(dims)):
        wlim = max(128, limit)
        w = rng.integers(-wlim, wlim, (m, n)) * (rng.random((m, n)) < density)
        if n > 2:
            w[:, 0] = 0
        b = rng.integers(-limit * limit, limit * limit, n)
        shift = bits
        layers.append({"weights": w.tolist(), "bias": b.tolist(), "shift": shift})
        y = (y @ w + b + (1 << (shift - 1))) >> shift
        y = np.clip(
            y, *((-limit, limit - 1) if k == len(dims) - 2 else (0, 2 * limit - 1))
        )
    options = {"lanes": width} if width else {"budget": 7, "matching": "greedy"}
    compile_model({"bits": bits, "layers": layers}, out, steps=300, trials=3, **options)
    for name, data in [("stim", x), ("gold", y)]:
        (out / f"{name}.hex").write_text(
            "".join(f"{pack(row, bits):x}\n" for row in data)
        )
    (out / "tb.sv").write_text(f"""
module tb;
 reg clk=0,rst_n=0,iv=0,ordy=0;
 integer sent=0,received=0,cycles=0;
 reg [{dims[0] * bits - 1}:0] stim[0:{len(x) - 1}];
 reg [{dims[-1] * bits - 1}:0] gold[0:{len(x) - 1}];
 wire [{dims[-1] * bits - 1}:0] dout;
 wire ir,ov;
 wire [{dims[0] * bits - 1}:0] din=stim[sent];
 kernel dut(.*);
 always #5 clk=~clk;
 initial begin
   $readmemh("stim.hex",stim);
   $readmemh("gold.hex",gold);
   repeat(3) @(negedge clk);
   rst_n=1;
 end
 always @(negedge clk) if(rst_n) begin
   ordy=(cycles%41>=17);
   iv=sent<{len(x)} && (iv || cycles%5!=0);
 end
 always @(posedge clk) if(rst_n) begin
   cycles<=cycles+1;
   if(cycles>100000) $fatal(1,"timeout");
   if(iv && ir) begin sent<=sent+1; iv<=0; end
   if(ov && ordy) begin
     if(dout!==gold[received]) $fatal(1,"vector %0d: %h expected %h",received,dout,gold[received]);
     if(received=={len(x) - 1}) $finish;
     received<=received+1;
   end
 end
endmodule
""")
    for cmd in (
        ["iverilog", "-g2012", "-s", "tb", "-o", "sim", "kernel.sv", "tb.sv"],
        ["vvp", "sim"],
    ):
        result = subprocess.run(
            cmd, cwd=out, capture_output=True, text=True, timeout=30, check=False
        )
        if result.returncode:
            raise AssertionError(
                f"{cmd[0]} exit {result.returncode}: {result.stdout}{result.stderr}"
            )
