"""Chain strips with several wheels per cell. argv: pattern (h=hub, r=relay; e.g. hh = 2 wheels, direct links; hrh..) areamin areamax seconds. Rows stacked by v2 with no link."""
import sys,time,json,itertools,os,random; sys.path[:0]=["../sgns_scale_v1"]
import numpy as np, graphs as G
OFF=sorted(G.OFFSETS); OS=set(OFF); T0=time.time(); REL,CW=int(sys.argv[1][0]),int(sys.argv[1][1]); pat="h"+"r"*REL; A0,A1,SEC=map(int,sys.argv[2:5]); add=lambda p,q:(p[0]+q[0],p[1]+q[1]); N=lambda p:{add(p,o) for o in OFF}; g=[]
rng=random.Random(int(sys.argv[5]) if len(sys.argv)>5 else 0)
for a,b in itertools.combinations(OFF,2):
    com=sorted(N(a)&N(b)-{(0,0)})
    for s,t in itertools.combinations(com,2):
        for c in sorted(N(s)&N(t)-{a,b}-OS): g.append((a,b,s,t,c))
g=np.array(g)
def hnf(u,v):
    a,b=list(u),list(v)
    while a[1]: k=b[1]//a[1]; b=[b[0]-k*a[0],b[1]-k*a[1]]; a,b=b,a
    if b[1]<0: b=[-b[0],-b[1]]
    p=abs(a[0]); return p,b[0]%p,b[1]
n=len(pat); H=[i for i,x in enumerate(pat) if x=="h"]
def attempt(o,v2):
    pts,v1=[(0,0),*o[1:]],o[0]; A=abs(v1[0]*v2[1]-v1[1]*v2[0])
    if not A0<=A<=A1: return None
    p,q,r=hnf(v1,v2); cl=lambda x,y:((x-(y//r)*q)%p)+p*(y%r); X,Y=np.arange(A)%p,np.arange(A)//p; Ad=np.zeros((A,A),int)
    for ox,oy in OFF: np.add.at(Ad,(np.arange(A),cl(X+ox,Y+oy)),1)
    B=[int(cl(*x)) for x in pts]
    if len(set(B))<n: return None
    want=np.zeros((n,n),int)
    for i in range(1,n): want[0,i]=want[i,0]=2
    if (Ad[np.ix_(B,B)]!=want).any(): return None
    BA=Ad[:,B]; cand=[];lab=[]
    for h in H:
        C=cl(g[...,0]+pts[h][0],g[...,1]+pts[h][1]); S=np.sort(C,1); ok=(S[:,1:]!=S[:,:-1]).all(1); ok&=~np.isin(C,B).any(1); w=np.zeros((5,n),int); w[:2,h]=1; ok&=(BA[C]==w).all((1,2)); C,gg=C[ok],g[ok]
        dg=np.stack([Ad[C[:,i][:,None],C].sum(1) for i in range(5)],1); ok=(dg==np.array([2,2,3,3,2])).all(1); cand.append(C[ok]); lab+=[(h,tuple(map(tuple,(x+np.array(pts[h])).tolist()))) for x in gg[ok]]
    if min(map(len,cand))<CW: return "few"
    C=np.concatenate(cand); hit=np.zeros((len(C),A),np.float32); occ=hit.copy()
    for i in range(5): hit=np.maximum(hit,Ad[C[:,i]]>0); hit[np.arange(len(C)),C[:,i]]=1; occ[np.arange(len(C)),C[:,i]]=1
    ok=(hit@occ.T)==0; hub=np.array([x[0] for x in lab]); masks=[int("".join("1" if z else "0" for z in row[::-1]),2) for row in ok]; hm={h:int("".join("1" if z else "0" for z in (hub==h)[::-1]),2) for h in H}; bud=[3000]
    def rec(av,need,ch):
        bud[0]-=1
        if not any(need.values()): return ch
        if bud[0]<0: return None
        cs={h:(av&hm[h]) for h in H if need[h]}
        if any(bin(m).count("1")<need[h] for h,m in cs.items()): return None
        h=min(cs,key=lambda h:bin(cs[h]).count("1")/need[h]); m=cs[h]; bits=[i for i in range(len(C)) if m>>i&1]; rng.shuffle(bits)
        for i in bits:
            if not av>>i&1: continue
            r_=rec(av&masks[i],{**need,h:need[h]-1},ch+[i])
            if r_: return r_
            av&=~(1<<i)
            if bud[0]<0: return None
        return None
    s=rec((1<<len(C))-1,{h:CW for h in H},[])
    if not s: return "nofit"
    pos={}
    for k,h in enumerate(H):
        pos[f"y@{k}"]=pts[h]; j=h+1; m=0
        while j<n and pat[j]=="r": pos[f"r{m}@{k}"]=pts[j]; j+=1; m+=1
        for d,i in enumerate([i for i in s if lab[i][0]==h]): pos.update({f"{x}{d}@{k}":lab[i][1][e] for e,x in enumerate("abstc")})
    return dict(relays=REL,c=CW,area=int(A),per_wheel=A/len(H),v1=v1,v2=v2,pos=pos)
jobs=[]
V1=sorted({add(p,q) for p in OFF for q in OFF}-{(0,0)}-OS)
for v1 in V1:
  if v1<(0,0): continue
  for rs in itertools.combinations(sorted(N((0,0))&N(v1)),REL):
    o=(v1,*rs)
    for x in range(-24,25):
        for y in range(0,25):
            A=abs(v1[0]*y-v1[1]*x)
            if A0<=A<=A1: jobs.append((A,rng.random(),o,(x,y)))
jobs.sort(); st={}; print("jobs",len(jobs),flush=True); k=0
for A,_,o,v2 in jobs:
    if time.time()-T0>SEC: print("time; reached area",A,"tried",k,st); break
    k+=1; r=attempt(o,v2); 
    if isinstance(r,dict): import certs; print('periodic certificate',certs.check(r)); print("FOUND",json.dumps(r),"tried",k,st,"sec %.0f"%(time.time()-T0)); json.dump(r,open(os.path.dirname(os.path.abspath(__file__))+f"/strip_r{REL}c{CW}.json","w")); break
    st[r]=st.get(r,0)+1
else: print("exhausted",k,st)
