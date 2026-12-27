"""python train.py NAME  e.g. p56_D96_s1. Exact-moment lookup update, s 1.2, lr .8. exit 3 = paused. python train.py score"""
import sys,json,time; t0=time.time(); from pathlib import Path; P=Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); O=P/".tmp/tracks7/P4"; V2=P/"experiments/w2e/sim9_v2"; sys.path[:0]=[str(V2)]
import arms,numpy as np; from arms import sim,R1
n=sys.argv[1]
if n!="score":
    if (O/f"{n}.npy").exists(): sys.exit(0)
    a,D,s=n.split("_"); cf=dict(sim.DEF,update="lut_exact",s=1.2,lr=.8,pairs=float(a[1:])*1e6,D=int(D[1:]),seed=int(s[1:])); pl=np.load(R1/"payload_final.npz"); T=sim.Teacher(pl["X"],pl["banned"],cf)
    p,i=sim.train(T,cf,O/f"{n}.part.npz",every=20,limit_s=245-(time.time()-t0),log=lambda *a,**k:0); print(n,i["status"],i["chunks_done"],"/",i["chunks"],i["seconds"],"s max",i["max_field"],flush=True)
    if i["status"]=="paused": sys.exit(3)
    if i["status"]!="finished": sys.exit(4)
    np.save(O/f"{n}.npy",p); (O/f"{n}.json").write_text(json.dumps(i)); sys.exit(0)
d=arms.Dev(); ci=arms.ci; r={}
for s in (1,2,3):
    b=d(np.load(V2/f"runs/lut_s{s}.npy")); r[f"p28_D96_s{s}"]=dict(teacher=ci(b[0]),human=ci(b[1]))
    for f in sorted(O.glob(f"p*_s{s}.npy")): e=d(np.load(f)); r[f.stem]=dict(teacher=ci(e[0]),human=ci(e[1]),d_teacher=ci(e[0]-b[0]),d_human=ci(e[1]-b[1]))
V={}
for f in sorted(O.glob("p*_s?.npy")): V[f.stem]=d(np.load(f))
for a,b in (("p112_D96","p56_D96"),("p56_D192","p56_D96"),("p112_D192","p112_D96")):
    k=[s for s in (1,2,3) if f"{a}_s{s}" in V and f"{b}_s{s}" in V]
    for s in k: r[f"{a} - {b} s{s}"]=dict(d_teacher=ci(V[f"{a}_s{s}"][0]-V[f"{b}_s{s}"][0]),d_human=ci(V[f"{a}_s{s}"][1]-V[f"{b}_s{s}"][1]))
for a in ("p56_D96","p112_D96","p56_D192"):
    if all(f"{a}_s{s}" in V for s in (1,2,3)): m=np.mean([V[f"{a}_s{s}"]-d(np.load(V2/f"runs/lut_s{s}.npy")) for s in (1,2,3)],0); r[f"mean {a} - p28_D96"]=dict(d_teacher=ci(m[0]),d_human=ci(m[1]))
(O/"score.json").write_text(json.dumps(r,indent=1)); [print(k,v) for k,v in r.items()]
