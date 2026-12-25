"""Strict periodic placement: one cell repeated by a shift v; hub y is wired to the next cell's hub through L links.
L=1 is a direct hub-hub coupling. Induced: no extra edge between any two cells."""
import json, random, sys, time
from pathlib import Path
import graphs as G

HERE = Path(__file__).resolve().parent
OFF = G.OFFSETS


def cell(c, L):
    E = [e for i in range(c) for e in G.gadget_edges(i, "y")]
    chain = ["y"] + [f"r{k}" for k in range(L - 1)]
    E += list(zip(chain, chain[1:]))
    return E, (chain[-1], "y")          # wrap edge: last chain spin -> hub of the next cell


def search(c, L, v, seconds, seed=0):
    E, (tail, head) = cell(c, L)
    adj = {}
    for a, b in E:
        adj.setdefault(a, {}).setdefault(0, set()).add(b); adj.setdefault(b, {}).setdefault(0, set()).add(a)
    nodes = {n for e in E for n in e} | {"y"}
    def intended(a, b, k):         # is a (cell 0) wired to b (cell k)?
        if k == 0:
            return b in adj.get(a, {}).get(0, ())
        return (k == 1 and a == tail and b == head) or (k == -1 and a == head and b == tail)
    order = ["y"]
    while len(order) < len(nodes):
        order.append(max(sorted(nodes - set(order)), key=lambda n: sum(m in adj.get(n, {}).get(0, ()) for m in order) + 10 * any(intended(n, m, k) for m in order for k in (1, -1))))
    diff = lambda p, q: (q[0] - p[0], q[1] - p[1])
    KS = range(-6, 7)

    def fits(pos, n, p):
        for m, q in list(pos.items()) + [(n, p)]:
            for k in KS:
                r = (q[0] + k * v[0], q[1] + k * v[1])
                if m == n and k == 0:
                    continue
                if r == p:
                    return False
                if (diff(p, r) in OFF) != intended(n, m, k):
                    return False
        return True

    rng = random.Random(seed); end = time.time() + seconds
    def rec(pos, i, budget):
        if i == len(order):
            return pos
        budget[0] -= 1
        if budget[0] < 0 or time.time() > end:
            return None
        n = order[i]; cand = None
        for m, q in pos.items():
            for k in (0, 1, -1):
                if intended(n, m, k):
                    s = {(q[0] + k * v[0] + dx, q[1] + k * v[1] + dy) for dx, dy in OFF}
                    cand = s if cand is None else cand & s
        cand = [p for p in sorted(cand or ()) if fits(pos, n, p)]
        rng.shuffle(cand)
        for p in cand:
            pos[n] = p
            if rec(pos, i + 1, budget):
                return pos
            del pos[n]
        return None
    pos = {"y": (0, 0)}
    if not fits({}, "y", (0, 0)):
        return None
    while time.time() < end:
        if rec(pos, 1, [20000]):
            return dict(pos)
        pos = {"y": (0, 0)}
    return None


def verify(c, L, v, pos, M):
    E, (tail, head) = cell(c, L)
    sites = {(b, n): (p[0] + b * v[0], p[1] + b * v[1]) for b in range(M) for n, p in pos.items()}
    edges = {G.edge(sites[b, a], sites[b, z]) for b in range(M) for a, z in E} | {G.edge(sites[b, tail], sites[b + 1, head]) for b in range(M - 1)}
    want_sites = [sites[b, n] for b in range(M) for n in pos if not (b == M - 1 and n.startswith("r"))]
    keep = set(want_sites)
    return G.certificate(want_sites, {e for e in edges if e[0] in keep and e[1] in keep})


if __name__ == "__main__":
    c, L, budget = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    shifts = sorted({(a[0], a[1]) for a in OFF if a[0] > 0}) if L == 1 else [(x, y) for x in range(2, 10) for y in range(0, 6) if (x + y) % 2 == 0]
    if L == 3:
        shifts = [(x, y) for x in range(3, 13) for y in range(0, 7) if (x + y) % 2 == 1]
        random.Random(1).shuffle(shifts)
    t = time.time()
    for v in shifts:
        if time.time() - t > budget:
            break
        pos = search(c, L, v, min(12., budget / 6))
        if pos:
            cert = verify(c, L, v, pos, 16)
            print("FOUND c", c, "L", L, "v", v, cert, flush=True)
            (HERE / f"periodic_c{c}_L{L}.json").write_text(json.dumps(dict(c=c, L=L, v=v, pos=pos, cert16=cert)))
            break
    else:
        print("not found c", c, "L", L, round(time.time() - t), "s (not proof of impossibility)", flush=True)
