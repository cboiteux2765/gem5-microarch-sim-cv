# RISC-V Microarchitecture Performance Lab

A runnable, source-based gem5 study for CPU architecture/performance engineering. Compare in-order and out-of-order processors, cache hierarchy configurations, and workload locality using deterministic C++ computer-vision and memory kernels.

## Requirements and setup

Target: Ubuntu 24.04 Linux or Ubuntu under WSL2, x86-64 host. Run from the Linux filesystem (e.g. ~/projects), not /mnt/c, for build performance. No GPU required. gem5 builds are CPU/RAM/storage intensive; allow tens of GB of free disk and significant build time.

Pin gem5 to v24.1.0.3. From your Ubuntu shell:

```bash
sudo apt update
sudo apt install -y build-essential git m4 scons zlib1g-dev libprotobuf-dev protobuf-compiler libprotoc-dev libgoogle-perftools-dev python3-dev python3-pip python3-venv libboost-all-dev pkg-config g++-riscv64-linux-gnu
git clone --depth 1 --branch v24.1.0.3 https://github.com/gem5/gem5.git ~/gem5
cd ~/gem5
scons build/RISCV/gem5.opt -j4
# If memory-constrained, use -j2 or -j1.
cd ~/gem5/util/m5
scons riscv.CROSS_COMPILE=riscv64-linux-gnu- build/riscv/out/m5
ls build/riscv/out/libm5.a
~/gem5/build/RISCV/gem5.opt --version
```

If the RISCV build target is unavailable in your checkout, build `build/ALL/gem5.opt` instead (larger build), and use that executable in commands below. The experiment runner requires version 24.1.0.3.
See official [build instructions](https://www.gem5.org/documentation/general_docs/building) and [m5 utility README](https://github.com/gem5/gem5/blob/v24.1.0.3/util/m5/README.md) if the dependency names or compiler settings differ.

From the extracted project directory:

```bash
make test
make GEM5_ROOT="$HOME/gem5"
file build/bench-riscv
export GEM5="$HOME/gem5/build/RISCV/gem5.opt"
```

The native binary is an independent executable checksum oracle, not a simulator; its execution time is not used. The RISC-V binary is statically linked and contains official m5ops to identify the region of interest (ROI). It runs in syscall emulation (SE) mode. The host Linux kernel is not simulated; no guest OS image is needed.

## Run in order

```bash
# Inspect commands without executing (12 quick configurations).
python3 tools/run.py --gem5 "$GEM5" --out results/preview --dry-run

# A single real simulation first (new output directory required).
python3 tools/run.py --gem5 "$GEM5" --out results/smoke --limit 1
python3 tools/analyze.py results/smoke

# Run the quick matrix (3 workloads x 4 configurations).
python3 tools/run.py --gem5 "$GEM5" --spec experiments/quick.json --out results/quick
python3 tools/analyze.py results/quick

# Extended matrix (6 workloads x 11 configurations). Can take considerable time.
python3 tools/run.py --gem5 "$GEM5" --spec experiments/full.json --out results/full --timeout 7200
python3 tools/analyze.py results/full
python3 tools/model.py results/full
```

Use a fresh output path on every rerun, e.g. results/quick2. Start with the smoke run and inspect logs and config.ini before committing to the full matrix. No Python packages beyond the standard library are needed. Open the SVG plots in any web browser.

Direct one-off invocation, useful when studying the gem5 config:

```bash
"$GEM5" --outdir=results/manual configs/system.py --binary build/bench-riscv --kernel conv --size 128 --reps 3 --cpu o3 --l1d 32KiB --l2 256KiB --width 4
```

Use the runner for automated analysis because it creates required metadata and verifies checksums against the native workload.

## System model

One RISC-V core (MinorCPU in-order or O3CPU out-of-order), timing memory mode, 2 GHz target clock, split 32 KiB L1 instruction/data caches (4-way), 256 KiB unified L2 (8-way), 64-byte lines, LRU cache replacement, 512 MiB address range backed by a DDR3-1600 controller. Cache latencies, MSHRs and DRAM are held constant unless you edit the model. DDR3 chip capacity may exceed the assigned address range, producing an expected gem5 warning.

```
RISC-V CPU
  |       |
 L1I      L1D
  |       |
  +-- L2XBar -- L2 -- SystemXBar -- MemCtrl -- DDR3
```

This is a generic research configuration, not a model of a specific commercial processor. The cache size sweeps hold hit latency fixed; real larger caches may have different latency, area, and power. The O3 width knob adjusts several stage widths together, not only issue width. Minor ignores the width knob. The model uses integer workloads, avoids compiler auto-vectorization, and does not model a GPU or OS TLB page-table behavior.

## Workloads

Each takes KERNEL SIZE REPS. SIZE is the square matrix/image dimension and REPS the number of kernel iterations (1–100). Inputs are deterministic unsigned integers. Initialization and final checksum are outside the measured region. Initialization can warm cache state; these are not strictly cold-cache experiments. Matmul includes clearing the output each repetition; repeated runs retain warmed state. No C++ wall-clock is used.

| Kernel | Work | Expected bottleneck |
|---|---|---|
| matmul | naive ijk matrix multiplication | strided accesses and compute |
| matmul_tiled | 16x16 blocked matrix multiply | reuse, compute |
| conv | 3x3 unnormalized Gaussian image filter; zero border | stencil locality |
| transpose | untiled matrix transpose | strided stores |
| transpose_tiled | 16x16 blocked transpose | cache reuse |
| chase | dependent pointer traversal of shuffled cycle | memory latency |

The tiled and untiled pairs produce identical outputs for the same input. The runner compares every gem5 checksum against the native binary.

## Stats and interpretation

`m5_reset_stats(0,0)` immediately precedes the timed loop; `m5_dump_stats(0,0)` immediately follows it. Marker overhead and pipeline activity around the markers are not explicitly subtracted. gem5 automatically dumps again on exit, so the parser deliberately extracts the first completed dump and requires two complete blocks. The final exit dump includes other work and must not be mistaken for ROI data.

- IPC = retired instructions / CPU cycles; CPI is the inverse.
- Cache miss rate = demand misses / (demand hits + misses), undefined if no accesses.
- MPKI = 1000 x demand misses / retired instructions.
- Speedup = baseline ROI simTicks / variant ROI simTicks for the same kernel, size, repetitions. This also works if clock settings differ.
- Simulated seconds/ticks are target time; host elapsed seconds are simulator runtime, not target performance.
- L2 demand misses are events from the L2, not necessarily unique DRAM accesses.
- The global simInsts and CPU numCycles are ROI counters for this one-core setup. The parser expects the pinned release; it rejects missing stats rather than fabricating zeros.

The analyzer also creates algorithm_comparison.csv for direct naive-vs-tiled speedup at matched hardware settings. The architecture speedup charts use the baseline of each algorithm, not naive-vs-tiled speedup.

## Directory contents

| File | Purpose |
|---|---|
| README.md | setup, execution, system model, results |
| Makefile | native tests and static RISC-V workload compilation |
| workloads/bench.cpp | six C++ kernels, ROI markers, deterministic checksum |
| configs/system.py | gem5 SimObject declarations and simulation entry point |
| experiments/quick.json | 12-run smoke-study matrix |
| experiments/full.json | 66-run extended matrix |
| tools/run.py | expand experiment matrix, run gem5, capture logs and verify results |
| tools/stats.py | strict ROI parser and metrics |
| tools/analyze.py | cross-check results, compute baseline speedup, CSV/SVG plots |
| tools/model.py | calibrated counter-based CPI model and held-out evaluation |
| tests/test_lab.py | native kernel, parser, matrix, analyzer, model unit tests |
| docs/EXPERIMENTS.md | research plan, analysis questions and learning extensions |
| .gitignore | ignore generated artifacts |

Output per experiment:
- manifest.json: simulator and binary hashes, config hash, full input spec.
- Each run directory: run.log, run.json (config/metrics or error), gem5 stats.txt, config.ini and other gem5-generated output.
- analysis/summary.csv, algorithm_comparison.csv (when matched pairs are present), and four SVG plots; cpi_model.json and cpi_predictions.csv after model step.

If a run fails, inspect its run.log and run.json. The analyzer rejects incomplete/failed studies. If the parser reports missing stats, inspect stats.txt and config.ini; verify gem5 version and counter names before adapting the parser. If a binary fails on an unsupported syscall/instruction, verify static RV64GC ELF and compiler flags, and use the exact supported gem5 release. Do not suppress errors or replace missing counters with zero.

## Learning

Study in this order:
1. [Learning gem5](https://www.gem5.org/documentation/learning_gem5/introduction/) and [gem5 statistics](https://www.gem5.org/documentation/learning_gem5/part1/gem5_stats/).
2. RISC-V pipeline hazards, scoreboarding, branch prediction, reorder buffer, renaming, load/store queues.
3. Cache indexing, associativity, write policies, MSHRs, memory-level parallelism, bandwidth vs latency.
4. [gem5 M5ops](https://www.gem5.org/documentation/general_docs/m5ops/) and ROI methodology.
5. [ChampSim](https://champsim.github.io/ChampSim/) for cache/predictor research; full-system virtual memory and TLBs later.

Read docs/EXPERIMENTS.md for a detailed research workflow and limitations. The counter-based model in tools/model.py uses measured cache events, not a first-principles predictor. It trains on one set of kernel names and evaluates on different names; compares MAE against a simple constant predictor.

## Validation status

Native compilation, deterministic kernel tests (including Python convolution oracle and tiled/untiled comparisons), synthetic ROI parser fixtures, experiment expansion, analyzer and model tests were executed during packaging. The target gem5 binary and RISC-V cross compiler were not available in the packaging environment; real gem5 simulation and cross-compilation are not verified here. No benchmark numbers are claimed. Run the smoke command on your machine before the full experiment.
