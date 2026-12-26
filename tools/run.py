#!/usr/bin/env python3
"""Run a JSON experiment matrix sequentially; preserve all raw artifacts."""
import argparse
import hashlib
import itertools
import json
import pathlib
import re
import subprocess
import time
from stats import extract, result_from_log

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIELDS = {"cpu","clock","l1i","l1d","l2","l1_assoc","l2_assoc","width"}
KERNELS = {"matmul","matmul_tiled","conv","transpose","transpose_tiled","chase"}

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def matrix(spec):
    if set(spec)!= {"workloads","baseline","variants"} or set(spec["baseline"])!=FIELDS:
        raise ValueError("invalid experiment schema")
    variants=[("baseline", spec["baseline"])]
    seen={"baseline"}
    for v in spec["variants"]:
        name=v["name"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+",name) or name in seen:
            raise ValueError("invalid or duplicate variant")
        delta={k:x for k,x in v.items() if k!="name"}
        if not delta or not set(delta)<=FIELDS:
            raise ValueError("invalid variant fields")
        seen.add(name)
        variants.append((name,{**spec["baseline"],**delta}))
    ids=set()
    for w, (name, cfg) in itertools.product(spec["workloads"],variants):
        if (set(w)!={"kernel","size","reps"} or w["kernel"] not in KERNELS
            or not isinstance(w["size"],int) or not 3<=w["size"]<=1024
            or not isinstance(w["reps"],int) or not 1<=w["reps"]<=100):
            raise ValueError("invalid workload")
        ident=f'{w["kernel"]}-n{w["size"]}-r{w["reps"]}--{name}'
        if ident in ids: raise ValueError("duplicate run")
        ids.add(ident)
        yield ident,w,name,cfg

def command(gem5, binary, out, w, cfg):
    cmd=[str(gem5),f"--outdir={out}",str(ROOT/"configs/system.py"),"--binary",str(binary)]
    for k,v in {**w,**cfg}.items():
        cmd.extend(["--"+k.replace("_","-"),str(v)])
    return cmd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gem5",type=pathlib.Path,required=True)
    p.add_argument("--binary",type=pathlib.Path,default=ROOT/"build/bench-riscv")
    p.add_argument("--reference",type=pathlib.Path,default=ROOT/"build/bench-native",help="native checksum oracle")
    p.add_argument("--spec",type=pathlib.Path,default=ROOT/"experiments/quick.json")
    p.add_argument("--out",type=pathlib.Path,required=True)
    p.add_argument("--limit",type=int,help="run first N cases for a smoke test")
    p.add_argument("--timeout",type=int,default=3600,help="seconds per simulation")
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    gem5,binary,out=(x.expanduser().resolve() for x in (args.gem5,args.binary,args.out))
    spec=json.loads(args.spec.read_text())
    cases=list(matrix(spec))
    if args.limit is not None:
        if args.limit<1: p.error("--limit must be positive")
        cases=cases[:args.limit]
    if args.timeout<1: p.error("--timeout must be positive")
    if args.dry_run:
        for ident,w,name,cfg in cases: print(json.dumps(command(gem5,binary,out/ident,w,cfg)))
        return
    reference=args.reference.expanduser().resolve()
    if not all(x.is_file() for x in (gem5,binary,reference)): p.error("gem5 or workload binary missing; build both native and RISC-V binaries")
    # Refuse overwrite to preserve reproducibility.
    version=subprocess.run([str(gem5),"--version"],capture_output=True,text=True,check=True).stdout.strip()
    if "24.1.0.3" not in version:
        raise SystemExit(f"Expected gem5 24.1.0.3; got {version!r}. Use the documented version.")
    # Run native checksum oracle before starting any simulation.
    expected={}
    for _,w,_,_ in cases:
        k=(w["kernel"],w["size"],w["reps"])
        if k not in expected:
            res=subprocess.run([str(reference),*map(str,k)],capture_output=True,text=True,
                               check=True,timeout=args.timeout)
            expected[k]=result_from_log(res.stdout)["checksum"]
    out.mkdir(parents=True,exist_ok=False)
    manifest={"gem5_version":version,"native_sha256":digest(reference),"gem5_sha256":digest(gem5),"workload_sha256":digest(binary),
              "config_sha256":digest(ROOT/"configs/system.py"),"spec":spec,"planned_count":len(cases)}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    failures=0
    for ident,w,name,cfg in cases:
        dest=out/ident
        dest.mkdir()
        cmd=command(gem5,binary,dest,w,cfg)
        record={"run":ident,"variant":name,**w,**cfg,"command":cmd,"status":"failed"}
        start=time.monotonic()
        print(f"Running {ident}",flush=True)
        try:
            with (dest/"run.log").open("w") as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=args.timeout)
            observed=result_from_log((dest/"run.log").read_text())
            if any(observed[k]!=w[k] for k in w): raise ValueError("workload metadata mismatch")
            if observed["checksum"]!=expected[(w["kernel"],w["size"],w["reps"])]:
                raise ValueError("RISC-V output disagrees with native reference")
            record.update(observed)
            record.update(extract(dest/"stats.txt"))
            record["status"]="ok"
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            record["error"]=str(e)
            failures+=1
            print(f"  FAILED: {e}",flush=True)
        record["host_elapsed_seconds"]=time.monotonic()-start
        (dest/"run.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(f"{len(cases)-failures}/{len(cases)} simulations succeeded")
    if failures: raise SystemExit(1)

if __name__=="__main__": main()
