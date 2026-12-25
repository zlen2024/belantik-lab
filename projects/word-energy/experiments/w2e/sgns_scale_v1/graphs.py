"""Candidate spin graphs for one word pair, their structure, and a strict (induced) placer on the ideal Z1 grid."""
import random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from w2e_z1_layout import OFFSETS, certificate, edge


def gadget_edges(d, y):     # one dimension of the y-controlled coupling (3 auxiliaries)
    s, t, a, b, c = (f"{k}{d}" for k in "stabc")
    return [(a, s), (a, t), (a, y), (b, s), (b, t), (b, y), (c, s), (c, t)]


def hub(D):
    return [e for d in range(D) for e in gadget_edges(d, "y")]


def ring_of_y(D, c=1):      # D/c copies of y in a ring, c dimensions on each copy
    M = D // c
    ring = [(f"y{m}", f"y{(m + 1) % M}") for m in range(M)] if M > 2 else [("y0", "y1")]
    return [e for d in range(D) for e in gadget_edges(d, f"y{d // c}")] + ring


def matching(D):            # y is not a spin: the coupling is clamped on or off, the host adds the D scores
    return [(f"s{d}", f"t{d}") for d in range(D)]


def prism(D, c=4):          # D/c blocks: rim ring on the centre word, rim ring on the context word, c match rungs
    E = []
    for b in range(D // c):
        for i in range(c):
            d, e = b * c + i, b * c + (i + 1) % c
            E += [(f"s{d}", f"t{d}"), (f"s{d}", f"s{e}"), (f"t{d}", f"t{e}")]
    return E


def structure(E):
    adj = {}
    for u, v in E:
        adj.setdefault(u, set()).add(v); adj.setdefault(v, set()).add(u)
    col, two = {}, True
    for r in adj:
        if r in col:
            continue
        col[r] = 0; stack = [r]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in col:
                    col[v] = 1 - col[u]; stack.append(v)
                elif col[v] == col[u]:
                    two = False
    return dict(spins=len(adj), edges=len(E), max_degree=max(map(len, adj.values())), two_colour=two)


def place(E, seconds=20, seed=0):
    """Induced embedding of a connected graph into the ideal Z1 offset graph, by backtracking with restarts."""
    adj = {}
    for u, v in E:
        adj.setdefault(u, set()).add(v); adj.setdefault(v, set()).add(u)
    order = [max(sorted(adj), key=lambda n: len(adj[n]))]
    while len(order) < len(adj):
        order.append(max(sorted(set(adj) - set(order)), key=lambda n: (len(adj[n] & set(order)), len(adj[n]))))
    nb = lambda p: {(p[0] + x, p[1] + y) for x, y in OFFSETS}
    end, rng = time.time() + seconds, random.Random(seed)

    def rec(pos, used, i, budget):
        if i == len(order):
            return pos
        budget[0] -= 1
        if budget[0] < 0 or time.time() > end:
            return None
        n = order[i]
        placed = [m for m in order[:i] if m in adj[n]]
        cand = set.intersection(*[nb(pos[m]) for m in placed]) - used
        others = [pos[m] for m in order[:i] if m not in adj[n]]
        cand = [p for p in sorted(cand) if not nb(p) & set(others)]
        rng.shuffle(cand)
        for p in cand:
            pos[n] = p
            out = rec(pos, used | {p}, i + 1, budget)
            if out:
                return out
            del pos[n]
        return None

    while time.time() < end:
        out = rec({order[0]: (0, 0)}, {(0, 0)}, 1, [20000])
        if out:
            return out
    return None


def tile(E, pos, blocks, per_row, names):
    """Copy one placed block `blocks` times with isolation and verify the whole layout with certificate()."""
    xs, ys = zip(*pos.values())
    w, h = max(xs) - min(xs) + 5, max(ys) - min(ys) + 5      # longest offset is 4, so a gap of 5 isolates blocks
    sites, edges = {}, set()
    for b in range(blocks):
        dx, dy = (b % per_row) * w, (b // per_row) * h
        for n, (x, y) in pos.items():
            sites[names(b, n)] = (x + dx, y + dy)
        edges |= {edge(sites[names(b, u)], sites[names(b, v)]) for u, v in E}
    return certificate(list(sites.values()), edges), sites
