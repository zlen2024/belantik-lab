"""Exhaustive search for a doubly periodic induced placement: one W3 wheel per cell, hub links along v1 (L1 spins steps) and v2 (L2). argv: L1 L2 areamin areamax seconds"""
import sys,time,json,itertools,os; sys.path[:0]=["../sgns_scale_v1"]
import numpy as np, graphs as G
OFF=sorted(G.OFFSETS); OS=set(OFF); T0=time.time(); L1,L2,A0,A1,SEC=map(int,sys.argv[1:6]); add=lambda p,q:(p[0]+q[0],p[1]+q[1])
N=lambda p:{add(p,o) for o in OFF}; g=[]
for a,b in itertools.combinations(OFF,2):
    com=sorted(N(a)&N(b)-{(0,0)})
    for s,t in itertools.combinations(com,2):
        for c in sorted(N(s)&N(t)-{a,b}-OS): g.append((a,b,s,t,c))
g=np.array(g); print("gadgets",len(g),flush=True)
def paths(L):          # end vector -> list of relay tuples
    R={}
    if L==0: return {(x,y):[()] for x in range(-24,25) for y in range(-24,25)}
    for o in itertools.product(OFF,repeat=L):
        p=(0,0); r=[]
        for q in o: p=add(p,q); r.append(p)
        if len(set(r))==L and (0,0) not in r: R.setdefault(p,[]).append(tuple(r[:-1]))
    return R
P1,P2=paths(L1),paths(L2)
def hnf(u,v):
    a,b=list(u),list(v)
    while a[1]: k=b[1]//a[1]; b=[b[0]-k*a[0],b[1]-k*a[1]]; a,b=b,a
    if b[1]<0: b=[-b[0],-b[1]]
    p=abs(a[0]); return p,b[0]%p,b[1]
seen=set(); jobs=[]
for u in P1:
    if not(u[0]>0 and u[1]>=0): continue            # rotation symmetry
    for v in P2:
        A=u[0]*v[1]-u[1]*v[0]
        if A0<=abs(A)<=A1 and (v[1]>0 or (v[1]==0 and v[0]>0)): jobs.append((abs(A),max(u[0]**2+u[1]**2,v[0]**2+v[1]**2),u,v))
jobs.sort(); print("lattices",len(jobs),flush=True); tried=0; st=[0,0]
for A,_,u,v in jobs:
    if time.time()-T0>SEC: print("stopped at area",A,"tried",tried); break
    tried+=1; p,q,r=hnf(u,v); cl=lambda x,y:((x-(y//r)*q)%p)+p*(y%r)
    X,Y=np.arange(A)%p,np.arange(A)//p; Ad=np.zeros((A,A),int)
    for ox,oy in OFF: np.add.at(Ad,(np.arange(A),cl(X+ox,Y+oy)),1)
    C=cl(g[...,0],g[...,1]); y=cl(0,0); S=np.sort(C,1); ok=(S[:,1:]!=S[:,:-1]).all(1)&(C!=y).all(1)
    ok&=(Ad[C,y]==np.array([1,1,0,0,0])).all(1); C2,g2=C[ok],g[ok]
    if len(C2)<3: st[0]+=1; continue
    dg=np.stack([Ad[C2[:,i][:,None],C2].sum(1) for i in range(5)],1); ok=(dg==np.array([2,2,3,3,2])).all(1); C2,g2=C2[ok],g2[ok]
    if len(C2)<3: st[0]+=1; continue
    hit=np.zeros((len(C2),A),bool); 
    for i in range(5): hit|=Ad[C2[:,i]]>0; hit[np.arange(len(C2)),C2[:,i]]=True
    occ=np.zeros((len(C2),A),bool); occ[np.arange(len(C2))[:,None],C2]=True
    for r1,r2 in itertools.product(P1[u],P2[v]):
        R=list(r1)+list(r2); rc=[cl(*x) for x in R]; B=[y]+rc
        if len(set(B))<len(B): continue
        # intended periodic degree inside the hub/relay net
        want=np.zeros((len(B),)*2,int); chains=[[0]+list(range(1,1+len(r1)))+[0]]+[] if L2==0 else [[0]+list(range(1,1+len(r1)))+[0],[0]+list(range(1+len(r1),len(B)))+[0]]
        for c_ in chains:
            for i,j in zip(c_,c_[1:]): want[i,j]+=1; want[j,i]+=1
        if (Ad[np.ix_(B,B)]!=want).any(): continue
        k=~hit[:,rc].any(1) if rc else np.ones(len(C2),bool); idx=np.nonzero(k)[0]
        if len(idx)<3: st[1]+=1; continue
        Cp=(hit[idx].astype(np.float32)@occ[idx].astype(np.float32).T)==0
        for i in range(len(idx)):
            n=np.nonzero(Cp[i,i+1:])[0]+i+1
            if len(n)<2: continue
            sub=Cp[np.ix_(n,n)]; w=np.argwhere(sub)
            if len(w):
                j,m=n[w[0][0]],n[w[0][1]]; pos={"y":(0,0)}; pos.update({f"h{e}":x for e,x in enumerate(r1)}); pos.update({f"v{e}":x for e,x in enumerate(r2)})
                for d,z in enumerate((i,j,m)): pos.update({f"{n_}{d}":tuple(map(int,g2[idx[z]][e])) for e,n_ in enumerate("abstc")})
                out=dict(L1=L1,L2=L2,area=int(A),v1=u,v2=v,pos=pos); print("FOUND",json.dumps(out),"tried",tried,"sec %.0f"%(time.time()-T0),flush=True)
                json.dump(out,open(os.path.dirname(os.path.abspath(__file__))+f"/cell_{L1}_{L2}.json","w")); sys.exit()
print("none up to",A1,"stats",st,"tried",tried,"sec %.0f"%(time.time()-T0))
