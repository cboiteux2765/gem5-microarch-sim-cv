"""gem5 v24.1.0.3 configuration. Execute via gem5.opt, not normal Python."""
import argparse
from pathlib import Path

import m5
from m5.objects import (
    AddrRange, Cache, DDR3_1600_8x8, L2XBar, MemCtrl, Process,
    RiscvMinorCPU, RiscvO3CPU, Root, SEWorkload, SrcClockDomain,
    System, SystemXBar, VoltageDomain, LRURP,
)

def cache(size, assoc, latency, mshrs):
    return Cache(size=size, assoc=assoc, tag_latency=latency,
                 data_latency=latency, response_latency=latency,
                 mshrs=mshrs, tgts_per_mshr=8, replacement_policy=LRURP())

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--kernel", required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--cpu", choices=["minor", "o3"], default="o3")
    p.add_argument("--clock", default="2GHz")
    p.add_argument("--l1i", default="32KiB")
    p.add_argument("--l1d", default="32KiB")
    p.add_argument("--l2", default="256KiB")
    p.add_argument("--l1-assoc", type=int, default=4)
    p.add_argument("--l2-assoc", type=int, default=8)
    p.add_argument("--width", type=int, default=4, choices=[1,2,4,8])
    a = p.parse_args()
    binary = str(Path(a.binary).resolve(strict=True))
    s = System()
    s.clk_domain = SrcClockDomain(clock=a.clock, voltage_domain=VoltageDomain())
    s.mem_mode = "timing"
    s.mem_ranges = [AddrRange("512MiB")]
    s.cache_line_size = 64
    s.cpu = RiscvMinorCPU() if a.cpu == "minor" else RiscvO3CPU()
    if a.cpu == "o3":
        for name in ("fetchWidth", "decodeWidth", "renameWidth", "dispatchWidth",
                     "issueWidth", "wbWidth", "commitWidth", "squashWidth"):
            setattr(s.cpu, name, a.width)
    s.membus = SystemXBar()
    s.l2bus = L2XBar()
    # Keep latencies and MSHRs fixed across size/associativity experiments.
    # Disable optional data prefetching by relying on Cache's NULL default.
    s.cpu.addPrivateSplitL1Caches(
        cache(a.l1i, a.l1_assoc, 2, 4),
        cache(a.l1d, a.l1_assoc, 2, 8))
    s.l2 = cache(a.l2, a.l2_assoc, 12, 16)
    s.l2.cpu_side = s.l2bus.mem_side_ports
    s.l2.mem_side = s.membus.cpu_side_ports
    s.cpu.createInterruptController()
    # BaseCPU connects private cache memory ports and uncached/walker ports.
    s.cpu.connectAllPorts(s.l2bus.cpu_side_ports, s.membus.cpu_side_ports,
                          s.membus.mem_side_ports)
    s.system_port = s.membus.cpu_side_ports
    s.mem_ctrl = MemCtrl(dram=DDR3_1600_8x8())
    s.mem_ctrl.dram.range = s.mem_ranges[0]
    s.mem_ctrl.port = s.membus.mem_side_ports
    s.workload = SEWorkload.init_compatible(binary)
    proc = Process()
    proc.cmd = [binary, a.kernel, str(a.size), str(a.reps)]
    s.cpu.workload = proc
    s.cpu.createThreads()
    root = Root(full_system=False, system=s)
    m5.instantiate()
    event = m5.simulate()
    print("SIM_EXIT", event.getCause(), "code=", event.getCode())
    if event.getCode() != 0 or "exiting with last active thread context" not in event.getCause():
        raise SystemExit(1)

if __name__ in ("__m5_main__", "__main__"):
    main()
