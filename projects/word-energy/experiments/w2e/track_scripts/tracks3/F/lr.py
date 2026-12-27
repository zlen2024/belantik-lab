"""exact arm, seed 0, one lr below the frozen grid's lower edge (.2). DEV only."""
import big as G; from pipe import Pairs, dev_set
d,neg,_=dev_set(5000)
for K,lr in ((1.25,.14),):
    e,i=G.train(Pairs(5000),"own",[0],K,lr,48,4_800_000); print("own K",K,"lr",lr,"DEV",G.auc(e[0],i,d,neg).mean(),i["seconds"],flush=True)
