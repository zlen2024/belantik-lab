# DEV only: strength of the PCA baseline by power, teacher v3; seed noise of DEV contrasts; lookup response range
import sys,numpy as np;from pathlib import Path;P=Path(__file__).resolve().parents[3];E=P/"experiments/w2e";sys.path.insert(0,str(E/"sim9_v2"));import arms as A,judge9 as J;H=E/"sim9_final/runs"
T=np.load(E/"sim9_v3/runs/teacher_v3.npz")["X"].astype(np.float32);c=A.cen(T);d=A.Dev();d.d=[(a,b,(c[a]*c[b]).sum(1),g,I) for a,b,_,g,I in d.d];M={}
for p in(0,.5,1,1.5):M[f"pca{p}"]=d(J.pca(T,96,p))
for k,f in dict(thrml=lambda s:A.R1/f"fin_K0.0_J1.0_D96_p56M_s{s}.npy",lut=lambda s:H/f"lut_s{s}.npy",w2v=lambda s:H/f"w2vlr35_s{s}.npy").items():M[k]=np.mean([d(np.load(f(s))) for s in(1,2,3)],0)
for k,v in M.items():print(k,"teacher",A.ci(v[0]),"human",A.ci(v[1]))
for a,b in(("lut","w2v"),("thrml","w2v"),("thrml","lut"),("w2v","pca0.5"),("thrml","pca0.5"),("pca0.5","pca1")):print(a,"-",b,"teacher",A.ci(M[a][0]-M[b][0]),"human",A.ci(M[a][1]-M[b][1]))
import lut;t=np.tanh(1);print("max / min log R per wheel",3*np.log(1+t),3*np.log(1-t),"lookup P at the maximum",np.interp(3*np.log(1+t),lut.x,lut.gx))
