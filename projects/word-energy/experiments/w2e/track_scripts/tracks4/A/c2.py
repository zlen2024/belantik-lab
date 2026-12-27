import sys,subprocess
from c1 import *
for a in sys.argv[1:]:
    sd,n=int(a[0]),a[2:]; E=table(sd); kw=dict(J[n]); 
    if n=="hand": kw["H0"]=handc(E)
    H=train(E,seed=sd,steps=400,**kw); np.save(O/f"H_{n}_s{sd}_400.npy",H); F,K=(S_sh,0.) if n=="sh" else (S_lad,1.25); ev(f"s{sd} {n}",H,E,F,K,ctx=("true","shuf") if n!="r1" else ("true","shuf","none","swap"))
