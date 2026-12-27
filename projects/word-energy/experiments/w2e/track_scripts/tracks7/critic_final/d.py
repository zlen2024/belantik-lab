# are the "same pairs" identical across CPU types? draws chunk 0 of seed 1 with the real Teacher class
import sys,hashlib,numpy as np;from pathlib import Path;P=Path(__file__).resolve().parents[3];E=P/"experiments/w2e";sys.path.insert(0,str(E/"sim9_v2"));sys.path.insert(0,str(E/"sim9_v1"));import sim
p=np.load(E/"sim9_v1/runs/payload_fin.npz");T=sim.Teacher(p["X"],p["banned"],dict(sim.DEF,s=1.2,pairs=56e6,seed=1,update="w2v",lr=.35));print("sha",T.sha[:12])
bad=0;n=0;hs=0
for q in range(6):w,x,y,m=T.draw(1,q);bad+=int((T.is_banned(w,x)&m).sum());n+=int(m.sum())
print("trained in 6 chunks",n,"banned pairs that pass the mask",bad)
w,x,y,m=T.draw(1,0);np.savez(Path(__file__).parent/f"draw_{sys.argv[1]}.npz",w=w,x=x,y=y,m=m)
