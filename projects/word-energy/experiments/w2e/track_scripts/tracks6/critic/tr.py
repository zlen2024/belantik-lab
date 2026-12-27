"""small exact-moment probes on the pilot rows (V about 5,000). usage: tr.py '{"n":..,"up":..}' ... ; seed 0 unless given"""
from lib import *
import sim, lut, jax, jax.numpy as jnp; from sim import d, rw, eng
z=np.load(R/"payload_pilot.npz"); X,ban=z["X"].astype(np.float32),z["banned"]; rows=np.load(R/"pilot_rows.npy"); W=np.load(R/"teacher_default.npz")["words"][rows].tolist(); ev=Ev(X,W); t00=time.time(); V=len(X)
class T(sim.Teacher):
    def draw(s,seed,q):
        if not s.cf.get("soft"): return super().draw(seed,q)
        w,x,_,m=d.Teacher.draw(s,seed,q); c=(s.X[w.ravel()]*s.X[x.ravel()]).sum(1)/s.sd; y=(8/(1+np.exp(-(c-s.cf["b"])/s.cf["s"]))).astype(np.float32).reshape(w.shape); return [w,x,y,m&~s.is_banned(w,x)]
cache={}
def go(a):
    cf=dict(sim.DEF,pairs=4.67e6,lr=.4,**{}); cf.update({"up":"pooled_exact","avg":0}); cf.update(a); up=sim.EXACT[cf["up"]]; G,CH,D,K=cf["G"],cf["CH"],cf["D"],float(cf["K"]); Q=int(cf["pairs"])//(G*CH)
    tk=json.dumps([cf[k] for k in("b","s","tau","half","k")]+[cf.get("soft",0),cf["cap"]]); cache.setdefault(tk,None)
    if cache[tk] is None: cache.clear(); cache[tk]=T(X,ban,cf)
    te=cache[tk]; te.cf=cf; rw.J=1.; rw.field_f(D//3,K); p=jnp.asarray(np.random.default_rng([cf["seed"],1]).normal(0,.1,(V,D)).astype(np.float32)) if not cf.get("warm") else jnp.asarray((lambda Z:Z/Z.std()*cf["warm"])(pca(X,D,1.)@np.linalg.qr(np.random.default_rng(5).normal(size=(D,D)))[0]).astype(np.float32)); keys=jax.random.split(jax.random.key(4000+cf["seed"]),CH); t=time.time(); A=0.; nA=0
    def f(p,a):
        w,x,y,m,l,k=a; e=up(k,p[w],p[x],y,K,0)*m[:,None]*l; return p.at[w].add(e[:,:D]).at[x].add(e[:,D:]),None
    F=jax.jit(lambda p,a:jax.lax.scan(f,p,a)[0])
    with eng.patched(True,True):
        for q in range(Q):
            fr=(q*CH+np.arange(CH))/(Q*CH); l=cf["lr"]*(np.clip(1-fr,1e-3,1) if not cf.get("const") else np.ones(CH)); p=jax.block_until_ready(F(p,(*te.draw(cf["seed"],q),jnp.asarray(l,jnp.float32),keys)))
            if cf["avg"] and q>=Q*(1-cf["avg"]): A=A+np.asarray(p); nA+=1
    E=np.asarray(p) if not nA else A/nA; Y=cen(E); Y=Y-Y.mean(0); e=np.linalg.eigvalsh(Y.T@Y); pr=e.sum()**2/(e**2).sum()
    o=ev.rep(a.get("n",json.dumps(a))[:34],cos(E)); print(f"      max {abs(E).max():.2f} sd {E.std():.2f} tanh>.9 {(abs(np.tanh(E))>.9).mean():.2f} partic {pr:.0f} {time.time()-t:.0f}s",flush=True)
    open(O/"tr.jsonl","a").write(json.dumps(dict(cf={k:v for k,v in cf.items() if k in("up","lr","b","s","tau","half","cap","soft","avg","seed","pairs","const","K","D")},**{k:(v if isinstance(v,str) else float(v)) for k,v in o.items()},partic=float(pr)))+"\n"); return E
if __name__=="__main__":
    if sys.argv[1]=="ref":
        ev.rep("teacher",cos(X)); [ev.rep(f"PCA-96 p{p}",cos(pca(X,96,p))) for p in(1.,1.5)]
    for j in sys.argv[1:]:
        if j=="ref": continue
        if time.time()-t00>200: print("not run",j); continue
        go(json.loads(j))
