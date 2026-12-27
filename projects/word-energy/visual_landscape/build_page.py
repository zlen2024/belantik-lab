import json, base64, numpy as np; from build_data import m, f, tJ, K, H
q = lambda X: (base64.b64encode(np.round(X / abs(X).max() * 32767).astype("<i2").tobytes()).decode(), float(abs(X).max() / 32767))
p = np.load(H / "map.npy"); p = p - (p.max(0) + p.min(0)) / 2; h, uh = q(m.h); g, ug = q(m.g); mp, _ = q(p)
d = dict(words=m.words, h=h, uh=uh, g=g, ug=ug, map=mp, K=K, f=f, tJ=float(tJ))
out = H / "energy_landscape.html"; out.write_text((H / "template.html").read_text(encoding="utf8").replace("/*DATA*/", json.dumps(d).replace("</", "<\\/")), encoding="utf8"); print(out.stat().st_size / 1e6, "MB")
