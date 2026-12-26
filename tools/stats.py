"""Strict ROI stats parser. Never silently substitute zero for a missing stat."""
import math
import re
from pathlib import Path

def parse_blocks(path):
    blocks, cur = [], None
    for line in Path(path).read_text().splitlines():
        if "Begin Simulation Statistics" in line:
            if cur is not None:
                raise ValueError("nested stats blocks")
            cur = {}
        elif "End Simulation Statistics" in line:
            if cur is None:
                raise ValueError("unmatched stats end")
            blocks.append(cur)
            cur = None
        elif cur is not None:
            cols = line.split("#", 1)[0].split()
            if len(cols) >= 2:
                try:
                    cur[cols[0]] = float(cols[1])
                except ValueError:
                    continue
    if cur is not None:
        raise ValueError("incomplete stats block")
    return blocks

def require(block, *names):
    for name in names:
        if name in block and math.isfinite(block[name]):
            return block[name]
    raise ValueError("missing/nonfinite statistic: " + " or ".join(names))

def count(block, prefix, kind):
    # gem5 vector totals are usually ::total; support scalar variants.
    return require(block, f"{prefix}.{kind}::total", f"{prefix}.{kind}")

def extract(path):
    blocks = parse_blocks(path)
    # One explicit ROI dump, then gem5's automatic final dump. Do not use the latter.
    if len(blocks) != 2:
        raise ValueError(f"expected 2 dumps (ROI and exit), got {len(blocks)}")
    b = blocks[0]
    cycles = require(b, "system.cpu.numCycles")
    insts = require(b, "simInsts")
    ticks = require(b, "simTicks")
    seconds = require(b, "simSeconds")
    if min(cycles, insts, ticks, seconds) <= 0:
        raise ValueError("nonpositive ROI runtime or instructions")
    d = {"cycles": int(cycles), "instructions": int(insts), "sim_ticks": int(ticks),
         "sim_seconds": seconds, "ipc": insts/cycles, "cpi": cycles/insts}
    for name, prefix in [("l1i","system.cpu.icache"),("l1d","system.cpu.dcache"),("l2","system.l2")]:
        hits = count(b, prefix, "demandHits")
        misses = count(b, prefix, "demandMisses")
        if min(hits, misses) < 0:
            raise ValueError("negative cache count")
        d.update({name+"_hits": int(hits), name+"_misses": int(misses),
                  name+"_miss_rate": misses/(hits+misses) if hits+misses else None,
                  name+"_mpki": 1000*misses/insts})
    return d

RESULT = re.compile(r"^RESULT kernel=(\w+) size=(\d+) reps=(\d+) checksum=(\d+)$", re.M)
def result_from_log(log):
    matches = RESULT.findall(log)
    if len(matches)!=1:
        raise ValueError("expected exactly one workload RESULT line")
    k,n,r,c = matches[0]
    return dict(kernel=k,size=int(n),reps=int(r),checksum=c)
