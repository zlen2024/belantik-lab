import run, bal, arms as A, numpy as np, sys; H=bal.H
X=A.cen(np.load(H.parent/"sim9_v3/runs/teacher_v3.npz")["X"].astype(np.float32)); O=H.parent/"sim9_final/runs"
F=dict(thrml=lambda s:A.R1/f"fin_K0.0_J1.0_D96_p56M_s{s}.npy",lut=lambda s:O/f"lut_s{s}.npy",w2v=lambda s:O/f"w2vlr35_s{s}.npy")
s=int(sys.argv[1])
for k,f in F.items(): v,_=run.fid(np.load(f(s)).astype(np.float32),X,500,3); print(k,s,"rho %.4f r10 %.4f"%tuple(v.mean(0)),flush=True)
