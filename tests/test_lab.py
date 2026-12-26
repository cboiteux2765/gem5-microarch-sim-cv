import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from stats import extract,result_from_log
from run import matrix,command
from analyze import collect,chart
from model import fit,predict

def block(cycles=1000,insts=500):
    d={"system.cpu.numCycles":cycles,"simInsts":insts,"simTicks":500000,"simSeconds":0.0000005}
    for pref in ["system.cpu.icache","system.cpu.dcache","system.l2"]:
        d[pref+".demandHits::total"]=90; d[pref+".demandMisses::total"]=10
    return "---------- Begin Simulation Statistics ----------\n"+"\n".join(f"{k} {v}" for k,v in d.items())+"\n---------- End Simulation Statistics ----------\n"

class TestLab(unittest.TestCase):
    def test_workloads(self):
        def run(k,n,r=2):
            log=subprocess.check_output([ROOT/"build/bench-native",k,str(n),str(r)],text=True)
            return result_from_log(log)["checksum"]
        for n in [3,17,32]:
            self.assertEqual(run("matmul",n),run("matmul_tiled",n))
            self.assertEqual(run("transpose",n),run("transpose_tiled",n))
        # Independently compute expected convolution using a Python reference.
        def input_vals(n):
            seed=12345; a=[]
            for _ in range(n*n):
                seed^=(seed<<13)&0xffffffff; seed^=seed>>17; seed^=(seed<<5)&0xffffffff
                a.append(seed&255)
            return a
        n=7; a=input_vals(n); c=[0]*(n*n)
        weights=[[1,2,1],[2,4,2],[1,2,1]]
        for i in range(1,n-1):
            for j in range(1,n-1):
                c[i*n+j]=sum(weights[y][x]*a[(i+y-1)*n+j+x-1] for y in range(3) for x in range(3))
        h=14695981039346656037
        for v in c: h=((h^v)*1099511628211)&0xffffffffffffffff
        self.assertEqual(run("conv",n),str(h))
        self.assertEqual(run("chase",17),run("chase",17))
        self.assertNotEqual(subprocess.run([ROOT/"build/bench-native","bad","16","1"],capture_output=True).returncode,0)

    def test_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"stats.txt"
            p.write_text(block()+block(cycles=9000))
            d=extract(p)
            self.assertEqual(d["cycles"],1000)
            self.assertEqual(d["ipc"],0.5)
            self.assertEqual(d["l1d_mpki"],20)
            p.write_text(block())
            with self.assertRaises(ValueError): extract(p)

    def test_matrix(self):
        spec=json.loads((ROOT/"experiments/quick.json").read_text())
        cases=list(matrix(spec))
        self.assertEqual(len(cases),12)
        ident,w,name,cfg=cases[0]
        self.assertEqual(name,"baseline")
        cmd=command(Path("/gem5"),Path("/bench"),Path("/out"),w,cfg)
        self.assertIn("--l1-assoc",cmd)
        self.assertEqual(cmd[0],"/gem5")

    def test_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"manifest.json").write_text('{"planned_count":2}')
            for v,t in [("baseline",100),("fast",50)]:
                d=root/v; d.mkdir()
                row={"kernel":"conv","size":16,"reps":1,"status":"ok","variant":v,
                     "checksum":"123","sim_ticks":t,"ipc":1.0}
                (d/"run.json").write_text(json.dumps(row))
            rows=collect(root)
            self.assertEqual(rows[1]["speedup_vs_baseline"],2)
            chart(root/"chart.svg",rows,"ipc","Test")
            self.assertIn("<svg",(root/"chart.svg").read_text())
            row["checksum"]="4"; (d/"run.json").write_text(json.dumps(row))
            with self.assertRaises(ValueError): collect(root)

    def test_model(self):
        rows=[{"l1i_mpki":i,"l1d_mpki":2*i,"l2_mpki":0,"cpi":1+i*0.1} for i in range(10)]
        m=fit(rows,0.0001)
        self.assertAlmostEqual(predict(m,{"l1i_mpki":11,"l1d_mpki":22,"l2_mpki":0}),2.1,places=4)
if __name__=="__main__": unittest.main()
