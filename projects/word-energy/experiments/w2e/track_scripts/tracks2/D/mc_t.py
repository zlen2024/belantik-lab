"""THRML (rw_fast program) on any hub graph with L-step links. argv lines file: topo L emb.npy N sweeps . Prints P bias, P slope vs warm-up, noise and tau from batch means."""
import sys,time,os,json; sys.path[:0]=[os.path.dirname(__file__)]
from hub import *; import rw_fast as F, equinox as eqx, graphs as G
from thrml import SamplingSchedule; from thrml.block_sampling import sample_with_observation; from thrml.observers import AbstractObserver
P=os.path.dirname(os.path.abspath(__file__)); BIN=32
class Bins(AbstractObserver):
    which:tuple=eqx.field(static=True); shapes:tuple=eqx.field(static=True); nb:int=eqx.field(static=True)
    def init(self): return jnp.zeros((),jnp.int32),[jnp.zeros((self.nb,)+s,jnp.int16) for s in self.shapes]
    def __call__(self,program,free,clamped,carry,it):
        n,cs=carry; return (n+1,[q.at[n//BIN].add(free[i].astype(jnp.int16)) for q,i in zip(cs,self.which)]),None
PER=int(sys.argv[2])
LL=lambda i: 8 if (i+1)%PER==0 else 2
def build_graph(t,M,L):
    """ids: s d,t d,abc d (as rw.graph), y, relays. Colour from hub-graph parity (L odd) ."""
    D=M*c; H=edges(t,M); n=5*D+M; E=[];w=[]; Q=rw.Q; col=-np.ones(M,int); col[0]=0; adj={}
    for i,j,_ in H: adj.setdefault(i,[]).append(j); adj.setdefault(j,[]).append(i)
    st=[0]
    while st:
        i=st.pop()
        for j in adj.get(i,[]):
            v=(col[i]+L)%2
            if col[j]<0: col[j]=v; st.append(j)
            else: assert col[j]==v,"not two-colourable"
    if not H: col[:]=0
    colour=np.zeros(n+sum(LL(i)-1 for i,_,_ in H),int); colour[5*D:n]=col; b=np.arange(D)//c; colour[:D]=colour[D:2*D]=col[b]; colour[2*D:5*D]=np.repeat(1-col[b],3)
    W={"a":{"s":Q["al"],"t":Q["al"],"y":Q["ay"]},"b":{"s":Q["al"],"t":Q["al"],"y":-Q["ay"]},"c":{"s":Q["e"],"t":-Q["e"]}}
    for d in range(D):
        ix={"s":d,"t":D+d,"a":2*D+3*d,"b":2*D+3*d+1,"c":2*D+3*d+2,"y":5*D+d//c}
        for u,z in G.gadget_edges(0,"y"): E.append((ix[u[0]],ix[z[0]])); w.append(W[u[0]][z[0]])
    k=n
    for i,j,K in H:
        L=LL(i)
        ch=[5*D+i]+list(range(k,k+L-1))+[5*D+j]
        for m in range(L-1): colour[k+m]=(col[i]+m+1)%2
        k+=L-1
        for u,z in zip(ch,ch[1:]): E.append((u,z)); w.append(float(np.arctanh(np.tanh(K)**(1/L))))
    E=np.array(E); assert (colour[E[:,0]]!=colour[E[:,1]]).all(); return E,np.array(w,np.float32),colour,np.bincount(E.ravel())
def fields(t,M,n,h,g,f):
    N,D=h.shape; aux=jnp.tile(jnp.array([rw.Q["a0"],-rw.Q["a0"],0.],h.dtype),(N,D)); y=jnp.full((N,M),f/2+c*(-.5*np.log(np.cosh(1.))+rw.Q["yb"]),h.dtype)
    return jnp.concatenate([h,g,aux,y,jnp.zeros((N,n-5*D-M),h.dtype)],1)
def mc(t,L,e,N,sw,key=11,warm0=0):
    D=e.shape[-1]; M=D//c; w,x,_=pairs(N); h,g=jnp.asarray(e[0][w]),jnp.asarray(e[1][x]); f0=base_f(t,M); Pm=np.asarray(marg_fn(t,M)(rw.log_R(h,g,c)+f0))
    E,ww,col,deg=build_graph(t,M,L); f=fields(t,M,len(col),h,g,f0).T; want=set(range(5*D,5*D+M)); key=jax.random.key(key)
    prog,bl=F.build(jax.random.fold_in(key,1),E.tolist(),ww,col.tolist(),f,want,32,"xoshiro"); k=jax.random.split(key,len(bl)+1); init=[jax.random.bernoulli(k[j],jax.nn.sigmoid(2*f[np.array(b)])) for j,b in enumerate(bl)]
    kp=tuple(j for j,b in enumerate(bl) if b[0] in want); ob=Bins(kp,tuple((len(bl[j]),N) for j in kp),sw//BIN)
    (_,cs),_=sample_with_observation(k[-1],prog,SamplingSchedule(0,sw,1),init,[],ob.init(),ob); ids=np.concatenate([bl[j] for j in kp]); y=np.concatenate([np.asarray(q) for q in cs],1)[:,np.argsort(ids)]/BIN
    return y,Pm.T,dict(spins=len(col),edges=len(E),maxdeg=int(deg.max()))
def se(v): return float(np.std(v,ddof=1)/len(v)**.5)
if __name__=="__main__":
    T=time.time()
    for l in open(P+"/"+sys.argv[1]):
        if not l.strip(): continue
        t,L,en,N,sw=l.split(); L,N,sw=int(L),int(N),int(sw); e=np.load(P+"/emb/"+en+".npy"); t1=time.time()
        y,Pm,info=mc(t,L,e,N,sw); Pc=Pm-Pm.mean(); R=dict(topo=t,L=L,emb=en,N=N,sweeps=sw,**info,Pmean=round(float(Pm.mean()),4))
        half=y.shape[0]//2; S=16; tail=y[half:]          # 512-sweep windows from second half
        nw=tail.shape[0]//S; win=tail[:nw*S].reshape(nw,S,*Pm.shape).mean(1); d=win-Pm; v=(Pm*(1-Pm)).mean()
        R["noise512"]=round(float((d**2).mean()**.5),4); R["tau_hub"]=round(float((d**2).mean()/v*512),1)
        vm=((y[half:]-Pm).mean(1)); vm=vm[:nw*S].reshape(nw,S,-1).mean(1); R["noise512_mean"]=round(float((vm**2).mean()**.5),4)
        for wm in (0,64,128,256,512,1024):
            a=y[wm//BIN:wm//BIN+S]
            if len(a)<S: continue
            d=a.mean(0)-Pm; bi=d.mean(0); sl=(d*Pc).sum(0)/(Pc**2).sum()*N; R[f"w{wm}"]=[round(float(bi.mean()),4),round(se(bi),4),round(1+float(sl.mean()),3),round(se(sl),3)]
        R["turn_tau"]=[round(float((((win-Pm)**2).mean((0,2))/(Pm*(1-Pm)).mean(1))[i]*512),0) for i in range(10,20)]; R["turn"]=PER
        R["sec"]=round(time.time()-t1); print(json.dumps(R),flush=True); open(P+"/mc_t.jsonl","a").write(json.dumps(R)+"\n")
        if time.time()-T>220: break
