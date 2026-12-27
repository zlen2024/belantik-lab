"""How much of the gain needs the free phase? Exact shared-error rule versus the same rule with P_bar fixed to 1/6 (hub never sampled)."""
from common import *
import sys
D=int(sys.argv[1]); seeds=[int(x) for x in sys.argv[2].split(",")]; lrs=[float(x) for x in sys.argv[3].split(",")]
def const_grad(K,c):
    def f(key,h,g,label):
        u,v=jax.vjp(lambda h,g:rw.log_R(h,g,c),h,g); return v(jnp.repeat((1/6-label)[:,None],h.shape[1]//c,1).astype(u.dtype))
    return f
orig=rw.pooled_grad; cf=[(s,l) for l in lrs for s in seeds]
for name,g in (("free P",orig),("const P=1/6",const_grad)):
    if len(sys.argv)>4 and name=="free P": continue
    rw.pooled_grad=g; t=time.time(); e,_=TM.train_many(FIT,NOISE,cf,D,"wheel",log=lambda *a,**k:None)
    print(name,"D",D,{f"s{s} lr{l}":round(gain(x),4) for (s,l),x in zip(cf,e)},"rms",[round(float((x**2).mean()**.5),2) for x in e],round(time.time()-t),"s",flush=True)
