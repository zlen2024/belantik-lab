from lib import *; from w2e_z1_layout import certificate, edge
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.collections import LineCollection
for M in (16,32):
    N,E,w,col,S=rw.graph(3,2,M,1.25); X=np.array([S[i] for i in range(len(N))]); deg=np.bincount(E.ravel(),minlength=len(N)); kind=np.array([n[0] for n in N])
    try: cert=certificate([tuple(map(int,x)) for x in X],{edge(tuple(map(int,X[u])),tuple(map(int,X[v]))) for u,v in E})
    except AssertionError as e: cert="FAIL: "+str(e)[:600]
    print(M,"nodes",len(N),"edges",len(E),"unique edges",len({tuple(sorted(e)) for e in E.tolist()}),"deg",deg.min(),deg.mean(),deg.max(),{k:(int((kind==k).sum()),int(deg[kind==k].max())) for k in "stabcyr"},"colours",np.bincount(col),"weights",{round(float(k),4):int((abs(w-k)<1e-5).sum()) for k in np.unique(w)},"\n",cert,flush=True)
json.dump(dict(certificate=cert,degree=[int(deg.min()),float(deg.mean()),int(deg.max())],nodes=[dict(name=n,xy=X[i].tolist(),colour=int(col[i]),role=("context" if n[0] in "stabcy" and int(n[1:])//(1 if n[0]=="y" else 3)%2==0 else "candidate") if n[0]!="r" else "relay") for i,n in enumerate(N)],edges=[dict(u=N[u],v=N[v],J=float(j)) for (u,v),j in zip(E,w)]),open(HERE/"graph_M32.json","w"))
C=dict(s="#1769C2",t="#D9600B",a="#8A94A6",b="#8A94A6",c="#8A94A6",y="#7440C9",r="#0F7F5A"); hue=[("#B22C6B" if n[0]=="t" and int(n[1:])//3%2==0 else C[n[0]]) for n in N]
one={i for i,n in enumerate(N) if (n[0] in "stabc" and int(n[1:])<6) or n in("y0","r0_0","y1")}; fig,(a,b)=plt.subplots(1,2,figsize=(24,11),gridspec_kw=dict(width_ratios=[2,1]))
for ax,keep,ms,lw in ((a,set(range(len(N))),16,.7),(b,one,420,2)):
    e=[k for k in range(len(E)) if set(E[k].tolist())<=keep]; ch=[{N[E[k][0]][0],N[E[k][1]][0]}=={"y","r"} for k in e]; ax.add_collection(LineCollection([X[E[k]] for k in e],colors=["#0F7F5A" if q else "#3B4660" if w[k]>0 else "#C62F45" for k,q in zip(e,ch)],linewidths=[lw*(3 if q else 1) for q in ch],zorder=1)); i=sorted(keep); ax.scatter(*X[i].T,c=[hue[k] for k in i],marker="s",s=ms,zorder=2); ax.set_aspect("equal"); ax.set(xlabel="x (site)",ylabel="y (site)")
for k in one: b.text(*X[k],N[k],color="white",ha="center",va="center",fontsize=7,zorder=3)
for l,k in (("s: word field, written twice (96)","#1769C2"),("t even wheel: context (48)","#B22C6B"),("t odd wheel: candidate (48)","#D9600B"),("a, b, c: auxiliary (288)","#8A94A6"),("y: hub (32)","#7440C9"),("r: relay (31)","#0F7F5A")): a.scatter([],[],marker="s",c=k,s=70,label=l)
for l,k in (("J > 0","#3B4660"),("J < 0","#C62F45"),("hub chain K = 1.25","#0F7F5A")): a.plot([],[],c=k,label=l)
a.legend(fontsize=11); a.set_title(f"Ladder: {len(N)} spins, {len(E)} edges (all fixed), degree {deg.min()} / {deg.mean():.2f} / {deg.max()}\ncertificate: {'pass, box '+str(cert['spans']) if isinstance(cert,dict) else 'FAIL'}. Ideal Z1 grid, not a chip run",fontsize=13); b.set_title("One repeated block: context wheel 0 and candidate wheel 1 (x 16)"); fig.tight_layout(); fig.savefig(HERE/"graph_M32.png",dpi=70)
