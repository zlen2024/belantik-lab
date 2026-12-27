import numpy as np, sys; from pathlib import Path; from scipy.stats import spearmanr
P = Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); O = P/".tmp/tracks5/plan"; z = np.load(O/"T.npz"); w = z["words"].tolist(); ix = {x:i for i,x in enumerate(w)}
un = lambda x: x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
def dev():
    o = {}
    for n in ("mturk287","simverb"):
        q = [l.split("\t") for l in (P/f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]; q = [(ix[a],ix[b],float(g)) for a,b,g in q if a in ix and b in ix]; o[n] = tuple(map(np.array, zip(*q)))
    return o
Dv = dev(); sc = lambda X: tuple(100*spearmanr((X[a]*X[b]).sum(1), g).statistic for a,b,g in Dv.values())
if __name__ == "__main__":
    G,V,W,S,F = [un(z[k].astype(np.float32)) for k in ("gnews","v3","wide","sgns300","v4")]; ok = z["gnews_ok"]>0; print("gnews ok", ok.mean(), {k: len(v[0]) for k,v in Dv.items()})
    miss = ~ok; A = np.linalg.solve(W[ok].T@W[ok]+np.eye(900), W[ok].T@G[ok]); G[miss] = un(W[miss]@A)
    def pc(X,k,c=1):
        X = un(X-X.mean(0)*c)
        if k: u,s,v = np.linalg.svd(X-X.mean(0), full_matrices=False); X = un(X-(X@v[:k].T)@v[:k])
        return X
    sh = lambda n,X: print(f"{n:42s} mturk {sc(X)[0]:.1f} simverb {sc(X)[1]:.1f} mean {np.mean(sc(X)):.1f}", flush=True)
    sh("v4 fields", F); sh("v4 centred", un(F-F.mean(0)))
    B = dict(g=G,v=V,w=W,s=S)
    for n,X in B.items(): [sh(f"{n} centre, drop {k} PC", pc(X,k)) for k in (0,1,3)]; sh(f"{n} raw", X)
    for k in (0,1):
        C = {n: pc(X,k) for n,X in B.items()}; mix = lambda **a: un(np.concatenate([C[n]*x for n,x in a.items()],1))
        for a in (dict(g=1,v=1),dict(g=1,v=1,w=1),dict(g=1,v=1,w=.7),dict(g=1,v=.7,w=.7),dict(g=1,v=1,w=.5),dict(g=1,v=1,s=.7),dict(g=1,v=1.4,w=1),dict(g=1,w=.7),dict(g=1,v=.5,w=1)): sh(f"drop{k} "+str(a), mix(**a))
    # PCA at D of the g+v+w teacher
    X = un(np.concatenate([pc(G,0),pc(V,0),pc(W,0)*.7],1)); X = X-X.mean(0); u,s,_ = np.linalg.svd(X, full_matrices=False)
    for D in (48,96,144,192,300): [sh(f"PCA-{D} power {p}", un(u[:,:D]*s[:D]**p)) for p in (1,.5)]
