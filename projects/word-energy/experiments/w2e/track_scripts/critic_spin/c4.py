# DEV pairs only + step1 checkpoint: tie rate, frequency-only score, per-dimension offset on noise pairs.
import numpy as np
S='experiments/w2e/sgns_spin_v1/runs/'; z=np.load(S+'data.npz'); p=z['dev_pairs']; n=z['dev_neg']; cnt=z['count']
print('same-token rate',(n==p[:,1:]).mean())
f=np.log(cnt); a=f[p[:,1]][:,None]; b=f[n]; print('freq-only AUC',((a>b)+.5*(a==b)).mean())
nn=z['dev_neg_noise'][:,:1]; C=np.load(S+'step1.npz')
for k in ('w2v','exact'):
    for s in range(3):
        e=C[k][s]; w,c=e[0][p[:,0]],e[1][nn[:,0]]
        d=w*c if k=='w2v' else np.log1p(np.tanh(.5)*np.tanh(w)*np.tanh(c)); t=d.sum(1)
        print(k,s,'mean noise score',round(float(t.mean()),3),'sd',round(float(t.std()),3),'per-dim mean',np.round(d.mean(0),2),'|tanh|>.9',round(float((abs(np.tanh(e))>.9).mean()),3))
