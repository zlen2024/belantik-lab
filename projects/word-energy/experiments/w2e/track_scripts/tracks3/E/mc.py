"""THRML check of the free phase. argv: jobs file; line: topo relays emb.npy-stem c N sweeps. L = 2, `relays` parallel relays per hub link (each carries K/relays).
Teacher-pair mix 1 positive : 5 negatives. BIN sweeps per bin; also a snapshot of the hubs at every bin end."""
import sys,os; sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),"../sgns_count_v1","../sgns_scale_v1","../sgns_chain_v1"]
from lib import *; import rw,rw_fast as F,equinox as eqx,graphs as G
from thrml import SamplingSchedule; from thrml.block_sampling import sample_with_observation; from thrml.observers import AbstractObserver
BIN=32; T0=time.time()
class Bins(AbstractObserver):
    which:tuple=eqx.field(static=True); shapes:tuple=eqx.field(static=True); nb:int=eqx.field(static=True)
    def init(self): z=lambda t:[jnp.zeros((self.nb,)+s,t) for s in self.shapes]; return jnp.zeros((),jnp.int32),z(jnp.int8),z(bool)
    def __call__(self,program,free,clamped,carry,it):
        k,a,b=carry; return (k+1,[q.at[k//BIN].add(free[i].astype(jnp.int8)) for q,i in zip(a,self.which)],[q.at[k//BIN].set(free[i].astype(bool)) for q,i in zip(b,self.which)]),None
def build(t,M,c,rel):
    D=M*c; m=5*D+M; Q=rw.Q; H=edges(t,M); E=[];w=[]; col=np.zeros(m+len(H)*rel,int); col[2*D:5*D]=1; col[m:]=1
    W={"a":{"s":Q["al"],"t":Q["al"],"y":Q["ay"]},"b":{"s":Q["al"],"t":Q["al"],"y":-Q["ay"]},"c":{"s":Q["e"],"t":-Q["e"]}}
    for d in range(D):
        ix={"s":d,"t":D+d,"a":2*D+3*d,"b":2*D+3*d+1,"c":2*D+3*d+2,"y":5*D+d//c}
        for u,z in G.gadget_edges(0,"y"): E.append((ix[u[0]],ix[z[0]])); w.append(W[u[0]][z[0]])
    k=m
    for i,j,K in H:
        for _ in range(rel):
            for u in (i,j): E.append((5*D+u,k)); w.append(float(np.arctanh(np.sqrt(np.tanh(K/rel)))))
            k+=1
    E=np.array(E); assert (col[E[:,0]]!=col[E[:,1]]).all(); return E,np.array(w,np.float32),col,np.bincount(E.ravel())
def pairs(N,seed=3):
    r=np.random.default_rng(seed); w=r.integers(0,n,N); x=top[w,(Z["cdf"][w]<r.random((N,1))).sum(1).clip(0,KNB-1)]; neg=r.random(N)<5/6; x[neg]=np.searchsorted(np.cumsum(q),r.random(neg.sum())).clip(0,n-1); return w,x
for l in open(P+"/"+sys.argv[1]):
    if not l.strip(): continue
    t,rel,en,c,N,sw=l.split(); rel,c,N,sw=int(rel),int(c),int(N),int(sw); tag=l.strip()
    if os.path.exists(P+"/mc.jsonl") and any(json.loads(a)["job"]==tag for a in open(P+"/mc.jsonl")): continue
    if time.time()-T0>150: break
    t1=time.time(); e=np.load(P+"/emb/"+en+".npy").astype(np.float32); D=e.shape[-1]; M=D//c; w,x=pairs(N); h,g=jnp.asarray(e[0][w]),jnp.asarray(e[1][x]); f0=base_f(t,M); Pm=np.asarray((1+marg(t)(hub_e(jnp.tanh(h),jnp.tanh(g),c,f0)[1].T))/2).T
    E,ww,col,deg=build(t,M,c,rel); aux=jnp.tile(jnp.array([rw.Q["a0"],-rw.Q["a0"],0.],h.dtype),(N,D)); y0=jnp.full((N,M),f0/2+c*(-.5*np.log(np.cosh(1.))+rw.Q["yb"]),h.dtype); f=jnp.concatenate([h,g,aux,y0,jnp.zeros((N,len(col)-5*D-M),h.dtype)],1).T
    want=set(range(5*D,5*D+M)); key=jax.random.key(11); prog,bl=F.build(jax.random.fold_in(key,1),E.tolist(),ww,col.tolist(),f,want,32,"xoshiro"); k=jax.random.split(key,len(bl)+1); init=[jax.random.bernoulli(k[j],jax.nn.sigmoid(2*f[np.array(b)])) for j,b in enumerate(bl)]
    kp=tuple(j for j,b in enumerate(bl) if b[0] in want); ob=Bins(kp,tuple((len(bl[j]),N) for j in kp),sw//BIN); (_,cs,sn),_=sample_with_observation(k[-1],prog,SamplingSchedule(0,sw,1),init,[],ob.init(),ob); o=np.argsort(np.concatenate([bl[j] for j in kp]))
    y=np.concatenate([np.asarray(a) for a in cs],1)[:,o].transpose(0,2,1).astype(np.float32)/BIN; s=np.concatenate([np.asarray(a) for a in sn],1)[:,o].transpose(0,2,1).astype(np.float32); v=(Pm*(1-Pm)).mean(); Pc=Pm-Pm.mean(); R=dict(job=tag,D=D,spins=len(col),edges=len(E),deg=int(deg.max()),absk=round(float(ww[-1]),3))
    a=y[len(y)//2:]; S=16; a=a[:len(a)//S*S].reshape(-1,S,N,M).mean(1); R["tau"]=round(float(((a-Pm)**2).mean()/v*512),1)
    for W in (0,128,256,512,1024):
        i=W//BIN
        if i+S<=len(y): d=y[i:i+S].mean(0)-Pm; z=(d*Pc).sum(1)/(Pc**2).sum()*N; R[f"w{W}"]=[round(float(d.mean()),4),round(1+float(z.mean()),3),round(float(z.std()/N**.5),3)]
    for gap in (32,64,128,256):                        # 8 reads, first read right after warm-up 256 + gap: effective number of independent reads
        i=256//BIN+np.arange(1,9)*gap//BIN-1
        if i[-1]<len(s): R[f"n8g{gap}"]=round(float(v/((s[i].mean(0)-Pm)**2).mean()),2)
    R["sec"]=round(time.time()-t1); print(json.dumps(R),flush=True); open(P+"/mc.jsonl","a").write(json.dumps(R)+"\n")
