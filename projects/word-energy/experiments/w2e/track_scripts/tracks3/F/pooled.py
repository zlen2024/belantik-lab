"""Missing control at V=5,000: no chain (K=0) but the host averages the 16 hub probabilities (rw.pooled_grad). Exact gradient, seed 0, DEV only."""
import sys, big as G; from pipe import Pairs, dev_set
d,neg,_=dev_set(5000); G.rw.own_grad=G.rw.pooled_grad; lr=float(sys.argv[1])
e,i=G.train(Pairs(5000),"own",[0],0.,lr,48,4_800_000); print("pooled K 0 lr",lr,"DEV",G.auc(e[0],i,d,neg).mean(),"max",i["max_abs"],round(i["seconds"]),flush=True)
