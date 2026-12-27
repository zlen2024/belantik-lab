from student import *
# args: name::json ... ; saves h_<name>.npy, appends results
import json
last=0
for a in sys.argv[1:]:
    n,j=a.split("::"); kw=json.loads(j); t1=time.time()
    if t1-t0+last>275: print("NOT RUN",a); continue
    h,sc,gd=train(**kw); np.save(OUT/f"h_{n}.npy",h); sd=kw.get("seed",0)
    full=sc(gd); np.save(OUT/f"sc_{n}.npy",full); q=show(f"{n}",full); show("   dev context shuffled",sc(gd[perm])); show("   no context",sc(gd*0)); print("  ",{k:round(v,3) for k,v in purity(h,table(sd),gd).items()},"max",round(float(abs(h).max()),2),"s",round(time.time()-t1),flush=True); last=time.time()-t1
