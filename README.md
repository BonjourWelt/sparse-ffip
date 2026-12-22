# Sparse FFIP

Compile fixed integer weight matrices into a streaming SystemVerilog accelerator
for FPGA inference. The compiler pairs inputs, schedules shared corrections
first, and emits the datapath and its instruction ROMs. A model can contain one
fully connected layer or a pipeline of layers.

## Quick start

Use Python 3.10 or later. From the repository root, install the package in a
virtual environment with `python -m pip install .`. NumPy and NetworkX are the
only runtime dependencies. If both are installed, the module also runs directly
from this directory.

Save this small illustrative specification as `model.json`.

```json
{
  "bits": 7,
  "layers": [
    {
      "weights": [[2, 0, -3], [1, 4, 5]],
      "bias": [0, 1, -2],
      "shift": 2
    }
  ]
}
```

```sh
python -m sparse_ffip model.json -o build --lanes 8
```

Choose a new output directory for each invocation. The installed command
`sparse-ffip` accepts the same arguments. For a multilayer model, use
`--budget 32` in place of `--lanes 8` to distribute up to 32 multiplier slots
across layers. The allocation minimizes the largest initiation interval, then
the sum of intervals, among schedules found within the search limits. Slot
counts describe parallel arithmetic capacity. Actual DSP usage depends on
synthesis.

## Arithmetic

* `weights[i][j]` connects input i to output j. Supply a rectangular integer
  matrix. Each layer's output count must match the next layer's input count.
* `bits` defaults to 7. This mode accepts signed 8-bit weights. Set it to 10
  for signed 10-bit weights and 10-bit activations throughout the network.
* `bias` is an optional vector of signed 32-bit integers in accumulator units,
  one per output. The default is zero. The compiler rejects accumulator bounds
  that exceed signed 32 bits.
* Supply an integer `shift` from 1 through 30 for each layer. The reference
  expression is `(x @ weights + bias + (1 << (shift - 1))) >> shift` with an
  arithmetic right shift. Hidden layers clamp to the unsigned activation
  range. Network inputs and final outputs use signed two's complement.

## Scheduling

For two input rows with S common nonzero columns, pairing saves S − 1
multiplications. The default `--matching maximum` maximizes the total saving
over disjoint pairs. Use `--matching greedy` to prioritize compilation speed.
Each pair contributes one input correction per vector. Constant weight products
are folded into the bias.

The scheduler balances output columns across single-write banks, issues one
correction per cycle at the start of each interval, and allows four cycles
before first use. It schedules difference chains of up to four stages and fills
free slots with direct products. The compiler tries up to 128 consecutive
interval lengths from its lower bound. `--trials` sets the attempts per length
(default 16). If the search fails, increase the trial count or change the lane
count. The routing pass reduces multiplexer fan-in without changing the interval.
Set `--steps 0` to skip its annealing search (default 40000 steps per layer).

## Hardware integration

Use `kernel.sv` with top module `kernel`. Run tools from the output directory
so that relative paths in `$readmemh` resolve, or add all generated
`l*_*.mem` files to the FPGA project as memory initialization files.
`manifest.json` summarizes layer sizes, lane counts and initiation intervals
in cycles. Each `l<number>.json` describes the bank mapping, input pairs,
schedule, ROM fields and accumulator bounds. These JSON files are for inspection.

| Port | Direction | Meaning |
| --- | --- | --- |
| clk | in | Rising-edge clock |
| rst_n | in | Synchronous active-low reset |
| din, iv, ir | in, in, out | Input vector, valid, ready |
| dout, ov, ordy | out, out, in | Output vector, valid, ready |

Element zero occupies the least significant bits. A transfer occurs on a rising
edge with valid and ready both high. Hold the input stable while valid is high
and ready is low. The pipeline supports output backpressure.

## Verification

Run `python -m unittest discover -s tests -v` from the repository root.
Install Icarus Verilog (`iverilog` and `vvp` on PATH) for RTL simulation.
Without it, unittest skips the RTL cases. The tests generate synthetic inputs
in temporary directories and compare hardware outputs against integer matrix
multiplication under backpressure.
