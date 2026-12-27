"""certificate() of a finite chain built from a periodic strip cell (one wheel per cell)."""
import sys; sys.path[:0]=["../sgns_scale_v1"]; import graphs as G; from w2e_z1_layout import certificate,edge
def check(r,M=16):
    v=r["v1"]; S={(k.split("@")[0],b):(p[0]+b*v[0],p[1]+b*v[1]) for k,p in r["pos"].items() for b in range(M) if k[0]!="r" or b<M-1}; E=[]
    for b in range(M):
        for d in range(r["c"]): E+=[((u if u=="y" else u,b),(z if z=="y" else z,b)) for u,z in G.gadget_edges(d,"y")]
        if b<M-1:
            for m in range(r["relays"]): E+=[(("y",b),(f"r{m}",b)),((f"r{m}",b),("y",b+1))]
    return certificate(list(S.values()),{edge(S[u],S[z]) for u,z in E})
