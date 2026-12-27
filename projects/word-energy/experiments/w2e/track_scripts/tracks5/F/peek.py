import numpy as np, json, sys
P="C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/"
z=np.load(P+"experiments/w2e/sim9_v1/runs/src.npz"); print({k:(z[k].shape,z[k].dtype) for k in z.files}, z["base"])
b=np.load(P+"experiments/w2e/sim9_v1/runs/banned_pairs.npy"); print(b.shape)
s=np.load(P+"experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz"); print(s.files, s["vocab"].shape)
import re
sys.path.insert(0,P+"experiments/w2e/bench9_v1"); import bench9
S=bench9.sets(); w=z["words"].tolist(); ix={a:i for i,a in enumerate(w)}; ban={tuple(x) for x in b}
print("benchmark pairs missing from banned:", {n:sum(1 for a,c,_ in r if a in ix and c in ix and tuple(sorted((ix[a],ix[c]))) not in ban) for n,r in S.items()})
print("identical-word rows", {n:sum(a==c for a,c,_ in r) for n,r in S.items()})
J={tuple(sorted(x[:2])) for x in S["MEN"]}; T=[l.split() for l in open(P+"experiments/gaussian_benchmark/data/MEN.txt")]; print(T[:3]); tt={tuple(sorted((a[0].rsplit("-",1)[0],a[1].rsplit("-",1)[0]))) for a in T}
print("only json",list(J-tt)[:12]); print("only txt",list(tt-J)[:12])
