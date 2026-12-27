"""Certificates (ideal Z1 grid, not a chip run) + reach of one extra spin."""
import sys; from pathlib import Path; sys.path.insert(0, "../../../scripts")
import rw, json, numpy as np, chain as C
from w2e_z1_layout import certificate, edge, OFFSETS
p = json.loads((rw.HERE / "periodic_c3_L2.json").read_text()); print("v", p["v"], "OFFSETS", len(OFFSETS))
for M in (8, 16, 32):
    names, E, w, col, S = rw.graph(3, 2, M, 1.); print(M, len(names), certificate(list(S.values()), {edge(S[a], S[b]) for a, b in E}))
    hub = [S[i] for i, n in enumerate(names) if n[0] == "y"]; used = set(S.values()); idx = {v: names[k] for k, v in S.items()}; best = {}
    for x, y in {(h[0] + a * dx, h[1] + a * dy) for h in hub for dx, dy in OFFSETS for a in (1, -1)} - used:
        nb = [idx[q] for q in {(x + a * dx, y + a * dy) for dx, dy in OFFSETS for a in (1, -1)} if q in idx]; k = sum(n[0] == "y" for n in nb); best.setdefault(k, []).append(sorted(set(nb)))
    k = max(best); print("  most hubs one free site can touch:", k, "| sites touching only hubs:", {q: sum(all(n[0] == "y" for n in s) for s in v) for q, v in best.items()})
    keep = [(a, b) for a, b in E if {names[a][0], names[b][0]} <= set("stab")]; d = np.bincount(np.array(keep).ravel()); print("  aux readout: active edges", len(keep), "max degree", d.max(), "components", M * 3)
