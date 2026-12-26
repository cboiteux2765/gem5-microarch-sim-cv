#!/usr/bin/env python3
"""Validate experiment records, calculate matched speedup, write CSV and SVG."""
import argparse
import csv
import html
import json
from pathlib import Path
from collections import defaultdict

def key(r): return (r["kernel"],r["size"],r["reps"])

def collect(root):
    manifest=json.loads((root/"manifest.json").read_text())
    records=[json.loads(p.read_text()) for p in sorted(root.glob("*/run.json"))]
    if len(records)!=manifest["planned_count"]: raise ValueError("Incomplete experiment: record count mismatch")
    if any(r["status"]!="ok" for r in records): raise ValueError("Failed simulations present; inspect run.log and run.json")
    groups=defaultdict(list)
    for r in records: groups[key(r)].append(r)
    rows=[]
    for k, group in groups.items():
        baselines=[r for r in group if r["variant"]=="baseline"]
        if len(baselines)!=1: raise ValueError(f"missing/duplicate baseline for {k}")
        b=baselines[0]
        if any(r["checksum"]!=b["checksum"] for r in group): raise ValueError(f"checksum mismatch for {k}")
        for r in group:
            item={k:v for k,v in r.items() if k not in {"command","status"}}
            item["speedup_vs_baseline"]=b["sim_ticks"]/r["sim_ticks"]
            rows.append(item)
    # Verify that algorithmic variants produce identical outputs at equal problem size.
    lookup={(r["kernel"],r["size"],r["reps"],r["variant"]):r for r in rows}
    for a,b in [("matmul","matmul_tiled"),("transpose","transpose_tiled")]:
        for (k,n,reps,v),r in lookup.items():
            if k==a and (b,n,reps,v) in lookup and r["checksum"]!=lookup[(b,n,reps,v)]["checksum"]:
                raise ValueError(f"algorithm checksum mismatch: {a} vs {b}")
    return sorted(rows,key=lambda r:(key(r),r["variant"]!="baseline",r["variant"]))

def algorithm_comparisons(rows):
    lookup={(r["kernel"],r["size"],r["reps"],r["variant"]):r for r in rows}
    results=[]
    for (k,n,reps,v),r in sorted(lookup.items()):
        if k not in ("matmul","transpose"): continue
        tiled=lookup.get((k+"_tiled",n,reps,v))
        if tiled is None: continue
        results.append({"kernel":k,"size":n,"reps":reps,"variant":v,
                        "naive_ticks":r["sim_ticks"],"tiled_ticks":tiled["sim_ticks"],
                        "tiling_speedup":r["sim_ticks"]/tiled["sim_ticks"],
                        "naive_instructions":r["instructions"],"tiled_instructions":tiled["instructions"],
                        "naive_l1d_mpki":r["l1d_mpki"],"tiled_l1d_mpki":tiled["l1d_mpki"]})
    return results

def write_csv(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader(); w.writerows(rows)

def chart(path,rows,metric,title):
    W=1050; left=325; plot=650; h=36; top=55
    finite=[r for r in rows if r[metric] is not None]
    if not finite: return
    maxval=max(r[metric] for r in finite) or 1
    if metric=="speedup_vs_baseline": maxval=max(maxval,1)
    H=top+h*len(finite)+50
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="20" y="28" font-family="sans-serif" font-size="20" font-weight="bold">{html.escape(title)}</text>']
    for i,r in enumerate(finite):
        y=top+i*h; v=r[metric]; width=plot*v/maxval
        name=html.escape(f'{r["kernel"]} n={r["size"]} / {r["variant"]}')
        parts.extend([f'<text x="15" y="{y+16}" font-family="sans-serif" font-size="12">{name}</text>',
                      f'<rect x="{left}" y="{y}" width="{width:.3f}" height="22" fill="{("#64748b" if r["variant"]=="baseline" else "#167ca5")}"/>',
                      f'<text x="{left+width+5:.3f}" y="{y+16}" font-family="sans-serif" font-size="12">{v:.3f}</text>'])
    if metric=="speedup_vs_baseline":
        x=left+plot/maxval
        parts.append(f'<path d="M{x} {top-5} V{top+h*len(finite)-10}" stroke="#e65100" stroke-dasharray="5 4"/>')
    parts.append("</svg>")
    path.write_text("\n".join(parts))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("root",type=Path); a=p.parse_args()
    rows=collect(a.root)
    dest=a.root/"analysis"; dest.mkdir(exist_ok=True)
    write_csv(dest/"summary.csv",rows)
    comparisons=algorithm_comparisons(rows)
    if comparisons: write_csv(dest/"algorithm_comparison.csv",comparisons)
    chart(dest/"speedup.svg",rows,"speedup_vs_baseline","ROI speedup vs matched baseline (higher is better)")
    chart(dest/"ipc.svg",rows,"ipc","Instructions per cycle")
    chart(dest/"l1d_mpki.svg",rows,"l1d_mpki","L1D demand misses per 1000 retired instructions")
    chart(dest/"l2_mpki.svg",rows,"l2_mpki","L2 demand misses per 1000 retired instructions")
    print(f"Analyzed {len(rows)} successful runs; results: {dest}")
if __name__=="__main__": main()
