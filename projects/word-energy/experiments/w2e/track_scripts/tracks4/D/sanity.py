from lib import *
print(NP, len(s), CW.shape, (CW < V).sum(1).min()); f = np.load(H / "occ.npz"); print({k: f[k].shape for k in f}, (f["ctx"] < V).sum(1).min())
z_ = np.load(W / "sgns_distill_v1/runs/teacher.npz"); g_ = z_["gnews"][:V].astype(np.float32); k_ = z_["gnews_ok"][:V]; g_ = n(g_ - g_[k_].mean(0)) * k_[:, None]; w = n((g_[PA] + g_[PB]) / 2)[pid]
for l in (0, .5): sc_ = np.einsum("nd,nkd->nk", w + l * n(pool(g_, CW)), g_[Cd]); p = per(sc_); print(l, p.mean(0).round(4), LC.metrics(DC, sc_[:, :30], sc_[:, 30:])["M"], "Track C reference .745 / .756")
