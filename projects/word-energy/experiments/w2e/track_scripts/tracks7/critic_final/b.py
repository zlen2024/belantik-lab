import numpy as np,json;from pathlib import Path;from scipy.stats import spearmanr,rankdata
D=np.load(Path(__file__).parent/"S.npy",allow_pickle=True).item();S,F=D["S"],D["F"];r=np.random.default_rng(1);B=3000
A,L,C,W,G,T,Pc="spin THRML","same, exact formula","chain, exact formula","Word2Vec same pairs","Google News, centred","teacher","PCA-96 p1 of teacher"
def wsp(I,x,y):
    a=rankdata(x[I],axis=1);b=rankdata(y[I],axis=1);a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True);return 100*(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
o={k:np.zeros((3,B+1)) for k in(A,L,C,W,G,T,Pc)};ta={k:[] for k in o}
for q,(n,(i,j,g)) in enumerate(F.items()):
    I=np.vstack([np.arange(len(g)),r.integers(0,len(g),(B,len(g)))])
    for k in o:o[k][q]=np.mean([wsp(I,x,g) for x in S[k,n]],0);ta[k].append(np.mean([100*spearmanr(x,S[T,n][0])[0] for x in S[k,n]]))
f=lambda a,b:(lambda d:(round(d[0],2),np.percentile(d[1:],(2.5,97.5)).round(2).tolist()))((o[a]-o[b]).mean(0))
for a,b in((A,G),(A,W),(A,L),(L,W),(C,W),(A,Pc),(W,Pc),(L,Pc),(W,T)):print(a,"-",b,f(a,b))
sd=lambda k:np.std([[100*spearmanr(x,F[n][2])[0] for x in S[k,n]] for n in F],axis=1,ddof=1).round(2)
seeds=lambda k:np.mean([[100*spearmanr(x,F[n][2])[0] for x in S[k,n]] for n in F],0).round(2)
for k in(A,L,C,W):print(k,"seed mean3",seeds(k),"agreement with teacher on final pairs",np.round(ta[k],1))
