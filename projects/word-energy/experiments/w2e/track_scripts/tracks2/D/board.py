"""Compact serpentine layout of the chain from strip_hr.json, turns routed by longer relay paths; checked with certificate. Writes board_M*.json."""
import sys,json,os,time; sys.path[:0]=["../sgns_scale_v1"]; import graphs as G; from w2e_z1_layout import certificate,edge
P=os.path.dirname(os.path.abspath(__file__)); OFF=sorted(G.OFFSETS); add=lambda p,q:(p[0]+q[0],p[1]+q[1])
cell=json.load(open(P+"/strip_hr.json")); v1,v2=cell["v1"],cell["v2"]; pos={k.split("@")[0]:tuple(v) for k,v in cell["pos"].items()}; pos["r"]=pos.pop("r0")
def build(M,per,shift):
    S={}; nr=-(-M//per); hub=[]
    for b in range(M):
        j,i=divmod(b,per); i=i if j%2==0 else per-1-i; k=i+j*shift; o=(k*v1[0]+j*v2[0],k*v1[1]+j*v2[1]); hub.append((j,k,o))
        for n,p in pos.items():
            if n!="r": S[f"{n}_{b}"]=add(p,o)
    E=[]
    for b in range(M):
        for i in range(3): E+=[(f"{u}_{b}",f"{z}_{b}") for u,z in G.gadget_edges(i,"y")]
    turns=[]
    for b in range(M-1):
        (j,k,o),(j2,k2,o2)=hub[b],hub[b+1]
        if j==j2: S[f"r{b}_0"]=add(pos["r"],o if k<k2 else o2); E+=[(f"y_{b}",f"r{b}_0"),(f"r{b}_0",f"y_{b+1}")]
        else: turns.append(b)
    Ls=[]
    for b in turns:
        occ=set(S.values()); A,Z=S[f"y_{b}"],S[f"y_{b+1}"]; nb=lambda p:{add(p,o) for o in OFF}&occ; sol=None
        for L in (2,4,6,8):
            cnt=[40000]
            def rec(path):
                cnt[0]-=1
                if cnt[0]<0: return None
                p=path[-1] if path else A; left=L-1-len(path)
                if left==0: return path if False else None
                cs=[]
                for o in OFF:
                    q=add(p,o)
                    if q in occ or q in path: continue
                    want=set(); 
                    if not path: want.add(A)
                    if left==1: want.add(Z)
                    if nb(q)!=want: continue
                    if any((q[0]-x[0],q[1]-x[1]) in G.OFFSETS for x in path[:-1]): continue
                    d=max(abs(q[0]-Z[0]),abs(q[1]-Z[1]))
                    if d>4*left: continue
                    cs.append((d,q))
                for d,q in sorted(cs):
                    if left==1: return path+[q]
                    r=rec(path+[q])
                    if r: return r
                return None
            sol=rec([])
            if sol: break
        if not sol: return None
        Ls.append(L); names=[f"y_{b}"]+[f"r{b}_{m}" for m in range(L-1)]+[f"y_{b+1}"]
        for n,p in zip(names[1:-1],sol): S[n]=p
        E+=list(zip(names,names[1:]))
    if len(set(S.values()))<len(S): return None
    try: C=certificate(list(S.values()),{edge(S[u],S[z]) for u,z in E})
    except AssertionError as e: return None
    return S,E,C,Ls
T=time.time()
for M in (8,16,32,64,96):
    best=None; tried=ok=0
    for per in range(2,M+1):
        for sh in (-2,-1,0,1,2):
            if (-(-M//per)-1)*abs(sh)>3*per or -(-M//per)>25: continue
            tried+=1; nr=-(-M//per)
            # lower bound on box from hubs only
            H=[((i+j*sh)*v1[0]+j*v2[0],(i+j*sh)*v1[1]+j*v2[1]) for j in range(nr) for i in (0,per-1)]; lb=(max(x for x,_ in H)-min(x for x,_ in H)+1)*(max(y for _,y in H)-min(y for _,y in H)+1)
            if best and lb>=best[0]: continue
            r=build(M,per,sh)
            if r: ok+=1; a=r[2]["spans"][0]*r[2]["spans"][1]; best=min(best or (9e9,),(a,per,sh,r),key=lambda q:q[0])
    D=3*M; old=((M-1)*6+ (15 if M>1 else 0),0)
    if best:
        a,per,sh,(S,E,C,Ls)=best; json.dump(dict(M=M,D=D,per_row=per,shift=sh,turn_steps=Ls,sites=S,edges=E,certificate=C),open(P+f"/board_M{M}.json","w")); print(f"M={M} D={D}: box {C['spans']} = {a}, sites {C['sites']}, fill {C['sites']/a:.3f}, degree {C['max_used_degree']}, per row {per} shift {sh} turns {Ls} tried {tried} ok {ok} sec {time.time()-T:.0f}",flush=True)
    else: print("M",M,"no layout",tried,flush=True)
try:
    sys.path.insert(0,"."); import rw,numpy as np
    for M in (8,16,32,64,96):
        n,E,w,c,S=rw.graph(3,2,M,1.); C=certificate([S[i] for i in range(len(n))],{edge(S[u],S[z]) for u,z in E}); print("diagonal M",M,C["spans"],C["spans"][0]*C["spans"][1],"sites",C["sites"],"fill %.4f"%(C["sites"]/C["spans"][0]/C["spans"][1]))
except Exception as e: print(repr(e))
