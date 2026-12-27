"""Doubly periodic induced placement (adapted from periodic.py): one wheel cell repeated by v1 and v2; hub linked to the hubs at +v1 and +v2 by L-edge paths.
python place2d.py c L seconds seed"""
import json, random, sys, time, itertools
import graphs as G
OFF = [tuple(o) for o in G.OFFSETS]; SET = set(OFF)
def build(c, L):
    E = [(a, b, (0, 0)) for i in range(c) for a, b in G.gadget_edges(i, "y")]
    for n, k in (("p", (1, 0)), ("q", (0, 1))):
        ch = ["y"] + [f"{n}{i}" for i in range(L - 1)]; E += [(a, b, (0, 0)) for a, b in zip(ch, ch[1:])] + [(ch[-1], "y", k)]
    adj = {}
    for a, b, k in E: adj.setdefault(a, set()).add((b, k)); adj.setdefault(b, set()).add((a, (-k[0], -k[1])))
    return E, adj
def search(adj, order, v1, v2, end, rng):
    det = v1[0] * v2[1] - v1[1] * v2[0]
    def canon(p):
        a = (p[0] * v2[1] - p[1] * v2[0]) * (1 if det > 0 else -1) // abs(det); b = (v1[0] * p[1] - v1[1] * p[0]) * (1 if det > 0 else -1) // abs(det)
        return (p[0] - a * v1[0] - b * v2[0], p[1] - a * v1[1] - b * v2[1]), (a, b)
    occ, pos = {}, {}                                   # canonical site -> (node, lattice index of the node's own cell-0 copy)
    def ok(n, p):
        r, kp = canon(p)
        if r in occ: return False
        seen = set()
        for o in OFF:
            q, kq = canon((p[0] + o[0], p[1] + o[1]))
            if q == r:                                   # neighbour is a copy of itself
                return False
            if q in occ:
                m, km = occ[q]; e = (m, (kq[0] - km[0], kq[1] - km[1]))
                if e not in adj[n]: return False
                seen.add(e)
        return all(e in seen for e in adj[n] if e[0] in pos)
    def rec(i, bud):
        if i == len(order): return True
        bud[0] -= 1
        if bud[0] < 0 or time.time() > end: return False
        n = order[i]; cand = None
        for m, k in adj[n]:
            if m in pos:
                q = pos[m]; b = (q[0] + k[0] * v1[0] + k[1] * v2[0], q[1] + k[0] * v1[1] + k[1] * v2[1]); s = {(b[0] + o[0], b[1] + o[1]) for o in OFF}; cand = s if cand is None else cand & s
        cand = [p for p in sorted(cand) if ok(n, p)]; rng.shuffle(cand)
        for p in cand:
            r, k = canon(p); pos[n] = p; occ[r] = (n, k)
            if rec(i + 1, bud): return True
            del pos[n], occ[r]
        return False
    if any(canon(o)[0] == (0, 0) for o in OFF): return None
    while time.time() < end:
        pos.clear(); occ.clear(); r, k = canon((0, 0)); pos["y"] = (0, 0); occ[r] = ("y", k)
        if rec(1, [3000]): return dict(pos)
    return None
def certify(E, pos, v1, v2, n1, n2):
    at = lambda n, a, b: (pos[n][0] + a * v1[0] + b * v2[0], pos[n][1] + a * v1[1] + b * v2[1])
    sites, ed = [], set(); keep = lambda n, a, b: a < n1 and b < n2 and not (n[0] == "p" and a == n1 - 1) and not (n[0] == "q" and b == n2 - 1)
    for a, b in itertools.product(range(n1), range(n2)):
        sites += [at(n, a, b) for n in pos if keep(n, a, b)]
        ed |= {G.edge(at(x, a, b), at(z, a + k[0], b + k[1])) for x, z, k in E if keep(x, a, b) and keep(z, a + k[0], b + k[1])}
    return G.certificate(sites, ed)
if __name__ == "__main__":
    c, L, budget, seed = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); E, adj = build(c, L)
    order = ["y"]
    while len(order) < len(adj):                         # most placed neighbours first
        order.append(max(sorted(set(adj) - set(order)), key=lambda n: sum(m in order for m, _ in adj[n])))
    rng = random.Random(seed); n = len(adj); par = L % 2; t0 = time.time(); tried = 0
    reach = {(0, 0)}
    for _ in range(L): reach = {(a[0] + o[0], a[1] + o[1]) for a in reach for o in OFF}
    vs = sorted(v for v in reach if v not in SET and abs(v[0]) + abs(v[1]) >= 5 and v[1] >= 0)
    while time.time() - t0 < budget:
        v1, v2 = rng.choice(vs), rng.choice(vs); det = abs(v1[0] * v2[1] - v1[1] * v2[0])
        if not 2 * n <= det <= 8 * n: continue
        tried += 1; pos = search(adj, order, v1, v2, min(time.time() + 3, t0 + budget), rng)
        if pos:
            certs = {f"{a}x{b}": certify(E, pos, v1, v2, a, b) for a, b in ((2, 4), (2, 16), (4, 4), (4, 16), (8, 8))}
            print("FOUND", c, L, v1, v2, "area", det, "spins/cell", n, certs, flush=True)
            json.dump(dict(c=c, L=L, v1=v1, v2=v2, pos=pos, certs=certs), open(f"../../../.tmp/tracks/C/grid_c{c}_L{L}.json", "w"), default=str); break
    else: print("not found", c, L, "tried", tried, "(not a proof)")
