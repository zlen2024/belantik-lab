"""V = 30,168 exact probes with checkpoints; DEV + fidelity only. big30.py name '{cf}' ; stops near 60 s, resumes"""
import time; t0=time.time()
from lib import *; import sim, lut
n,cf=sys.argv[1],dict(sim.DEF,**json.loads(sys.argv[2])); f=O/f"{n}.npy"
if f.exists(): sys.exit(0)
z=np.load(R/"payload_final.npz"); X=z["X"]; T=sim.Teacher(X,z["banned"],cf); p,i=sim.train(T,cf,O/f"{n}.part.npz",every=10,limit_s=75-(time.time()-t0),log=lambda *a,**k:0)
print(n,i["status"],i["chunks_done"],i["seconds"],"max",i["max_field"],flush=True)
if i["status"]=="finished":
    np.save(f,p); (O/f"{n}.part.npz").unlink(); w=np.load(R/"teacher_default.npz")["words"].tolist(); del T; ev=Ev(X.astype(np.float32),w); o=ev.rep(n,cos(p)); open(O/"big30.jsonl","a").write(json.dumps({k:(v if isinstance(v,str) else float(v)) for k,v in o.items()}|{"cf":cf})+"\n")
else: sys.exit(3)
