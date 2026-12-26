#!/usr/bin/env python3
"""Counter-based CPI model. Fit on chosen kernels, evaluate on held-out kernels."""
import argparse
import csv
import json
import math
from pathlib import Path
from analyze import collect, write_csv

FEATURES=("l1i_mpki","l1d_mpki","l2_mpki")
def solve(a,b):
    # Gaussian elimination with partial pivoting for a small dense system.
    a=[list(row)+[val] for row,val in zip(a,b)]
    n=len(a)
    for i in range(n):
        pivot=max(range(i,n),key=lambda j:abs(a[j][i]))
        a[i],a[pivot]=a[pivot],a[i]
        if abs(a[i][i])<1e-12: raise ValueError("singular regression")
        v=a[i][i]; a[i]=[x/v for x in a[i]]
        for j in range(n):
            if j!=i:
                v=a[j][i]; a[j]=[x-v*y for x,y in zip(a[j],a[i])]
    return [r[-1] for r in a]

def fit(rows, ridge=0.1):
    if len(rows)<5: raise ValueError("need at least five training observations")
    if ridge<=0: raise ValueError("ridge must be positive")
    means=[sum(r[f] for r in rows)/len(rows) for f in FEATURES]
    scales=[math.sqrt(sum((r[f]-m)**2 for r in rows)/len(rows)) or 1
            for f,m in zip(FEATURES,means)]
    x=[[1]+[(r[f]-m)/s for f,m,s in zip(FEATURES,means,scales)] for r in rows]
    n=len(x[0])
    gram=[[sum(row[i]*row[j] for row in x)+(ridge if i==j and i!=0 else 0)
           for j in range(n)] for i in range(n)]
    rhs=[sum(row[i]*r["cpi"] for row,r in zip(x,rows)) for i in range(n)]
    return {"features":list(FEATURES),"means":means,"scales":scales,"weights":solve(gram,rhs),"ridge":ridge}

def predict(model,r):
    x=[1]+[(r[f]-m)/s for f,m,s in zip(model["features"],model["means"],model["scales"])]
    return sum(a*b for a,b in zip(model["weights"],x))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--train",nargs="+",default=["matmul","conv","transpose"])
    p.add_argument("--test",nargs="+",default=["matmul_tiled","transpose_tiled","chase"])
    a=p.parse_args()
    if set(a.train)&set(a.test): p.error("train/test workloads must be disjoint")
    rows=collect(a.root)
    # Hold CPU type, clock, width fixed: fit a memory-configuration model.
    base=next(r for r in rows if r["variant"]=="baseline")
    rows=[r for r in rows if all(r[k]==base[k] for k in ("cpu","clock","width"))]
    train=[r for r in rows if r["kernel"] in a.train]
    test=[r for r in rows if r["kernel"] in a.test]
    if not test: p.error("no held-out rows; run experiments/full.json")
    model=fit(train)
    predictions=[]
    for r in test:
        pred=predict(model,r); actual=r["cpi"]
        predictions.append({"run":r["run"],"actual_cpi":actual,"predicted_cpi":pred,
                            "absolute_error":abs(pred-actual),"ape_pct":100*abs(pred-actual)/actual})
    mean=lambda x:sum(x)/len(x)
    naive=mean([r["cpi"] for r in train])
    report={**model,"train_count":len(train),"test_count":len(test),
            "train_kernels":a.train,"test_kernels":a.test,
            "mae_cpi":mean([r["absolute_error"] for r in predictions]),
            "mape_pct":mean([r["ape_pct"] for r in predictions]),
            "constant_baseline_mae_cpi":mean([abs(naive-r["actual_cpi"]) for r in predictions]),
            "note":"Uses observed gem5 cache misses; not a pre-simulation predictor or hardware correlation."}
    dest=a.root/"analysis"; dest.mkdir(exist_ok=True)
    (dest/"cpi_model.json").write_text(json.dumps(report,indent=2)+"\n")
    write_csv(dest/"cpi_predictions.csv",predictions)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
