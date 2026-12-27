"""How to call valley(): bank under its two sentences and under no context."""
import sys,json; from pathlib import Path; H=Path(__file__).parent; sys.path.insert(0,str(H)); from valley import *; from panel import *
ix={x:i for i,x in enumerate(words.tolist())}; q=json.loads((H/"prereg.json").read_text())["words"]["bank"]; c=[np.array([ix[x] for x in s["ctx"]]) for s in q]; bad=np.flatnonzero(~ok); ban=np.unique(np.r_[bad,ix["bank"],*c])
r=valley(np.stack([E[ix["bank"]]]*3),np.r_[3*pool(E,c),np.zeros((1,48))],words=E,nbr=nn[:,:10],ban=[ban]*3)
for j,n in enumerate(("sentence 1","sentence 2","none")):
    v,k=np.unique(r["word"][j][r["word"][j]>=0],return_counts=True); o=np.argsort(-r["S"][j][v])[:6]; print(n,"| spin minima",len(np.unique(r["spin"][j],axis=0)),"| hub minima",len(np.unique(r["hub"][j],axis=0)),"| word valleys",len(v),"lowest:",[f"{words[v[i]]} E={-r['S'][j][v[i]]:.2f} ({k[i]} starts)" for i in o])
