import json, sys, time
from pathlib import Path
import ringwheel as R
out = {}
for M in (4, 8, 16, 64):
    t = time.time(); r = None
    for gap in ((5, 5), (6, 6), (8, 8)):
        r = R.place_ring(M, gap=gap, tries=40 if M < 64 else 10)
        if r: break
    out[f"M{M}"] = r and dict(D=4 * M, seed=r["seed"], gap=gap, relay_links=r["chains"], **r["cert"], layout=r["sites"], couplings=r["edges"])
    print(M, "D", 4 * M, "FAIL" if not r else (r["cert"]["sites"], r["cert"]["edges"], r["cert"]["spans"], "maxdeg", r["cert"]["max_used_degree"], "links", min(r["chains"]), max(r["chains"])), round(time.time() - t), "s", flush=True)
    Path("placement.json").write_text(json.dumps(out, default=list))
