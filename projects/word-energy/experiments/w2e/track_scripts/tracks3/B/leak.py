import numpy as np, re
w=np.load("runs/data/vocab.npz")["words"]; t=np.fromfile("runs/data/tok_dev.bin",np.uint16); a=np.load("runs/data/art_dev.npy"); g=[]
for i in range(len(a)-1):
    x=t[a[i]:a[i+1]]; bad=np.flatnonzero(x>=65534); s=np.concatenate([[-1],bad]); e=np.concatenate([bad,[len(x)]]); j=(e-s).argmax(); r=x[s[j]+1:e[j]][:9]
    if len(r)>=7: g.append(" ".join(w[r]))
hit=set(); f="../corpus103/word2vec300_standard/train.txt"
n=0
for l in open(f,encoding="utf8"):
    n+=1; l=" "+" ".join(re.findall(r"[^\W\d_]+(?:'[a-z]+)?",l.lower()))+" "
    for q in g:
        if q not in hit and " "+q+" " in l: hit.add(q)
print(len(g),"dev probes,",len(hit),"found; lines",n)
