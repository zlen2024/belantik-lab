"""Frozen entry gate (PROTOCOL.md part 2): teacher agreement on DEV, THRML / exact >= .95. Never reads the nine sets."""
import json, numpy as np; from arms import Dev, R, R1, H, ci
d = Dev(); T = [d(np.load(R1 / f"soft_K1.25_J1.0_D96_p28M_s{s}.npy")) for s in (1, 2, 3)]; E = [d(np.load(R / f"spin_s{s}.npy")) for s in (1, 2, 3)]
t, e = np.mean(T, 0), np.mean(E, 0); r = ci(t[0] / e[0])
o = dict(thrml=[x[:, 0].round(2).tolist() for x in T], exact=[x[:, 0].round(2).tolist() for x in E], ratio=r, human_diff=ci(t[1] - e[1]), passed=bool(t[0, 0] / e[0, 0] >= .95)); (H / "result_entry.json").write_text(json.dumps(o, indent=1)); print(o)
