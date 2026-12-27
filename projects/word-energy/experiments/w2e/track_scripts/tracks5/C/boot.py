import sys; sys.argv = sys.argv[:1]; exec(open("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks5/C/pilot.py").read())
from scipy.stats import spearmanr; import glob
g = lambda n: (np.load(O/n)["p"]*2.**-18 if n.endswith("npz") else np.load(O/n)).astype(float)
R = {"reads704":"p_armreads_lr-18_4-512-64.npz","exact.5":"p_armhostavg_lr0.5.npy","surr":"p_armsurr_lr-18.npy","exact.5 s1":"p_armhostavg_lr0.5_seed1.npy","reads K0":"p_armreads_lr-18_K0.0.npz"}
C = {k: un(g(v)-g(v).mean(0)) for k,v in R.items()}; S = {}; sets = []
for a,b,y in tch.Dv.values():
    m = np.array([p in pos and q in pos for p,q in zip(a,b)]); sets.append((np.array([pos[p] for p in a[m]]),np.array([pos[p] for p in b[m]]),y[m]))
r = np.random.default_rng(0); B = [[r.integers(0,len(s[2]),len(s[2])) for s in sets] for _ in range(2000)]
f = lambda E,ix: np.mean([100*spearmanr((E[s[0][i]]*E[s[1][i]]).sum(1),s[2][i]).statistic for s,i in zip(sets,ix)]); full = [np.arange(len(s[2])) for s in sets]
print("n", [len(s[2]) for s in sets], {k: round(f(E,full),1) for k,E in C.items()}); s = {k: [f(E,ix) for ix in B[:600]] for k,E in C.items()}
for k in list(C)[1:]: q = np.array(s["reads704"])-s[k]; print("reads704 -",k, round(f(C["reads704"],full)-f(C[k],full),2), np.round(np.quantile(q,[.025,.975]),1))
a = np.r_[tuple((C["reads704"][a_]*C["reads704"][b_]).sum(1)[None])]; [print("held-pair cosine corr with", k, round(np.corrcoef(a,(C[k][a_]*C[k][b_]).sum(1))[0,1],3)) for k in list(C)[1:]]
