"""Ring of wheels. Wheel b: hub y_b, c dimensions, each with the 3-auxiliary y-switched coupling between s_d and t_d.
Hubs sit on a ring with coupling K. On the Z1 grid a ring edge is a chain of relay spins r (no field), which is exactly
equivalent to a direct coupling atanh(prod tanh K_link)."""
import graphs as G


def wheel(c, b=0, D0=0):
    return [e for i in range(c) for e in G.gadget_edges(D0 + i, f"y{b}")]


def nb(p):
    return {(p[0] + x, p[1] + y) for x, y in G.OFFSETS}


def route(sites, a, b, max_len=40):
    """Shortest path a..b whose interior sites touch no used site except their own end. BFS, so it is induced."""
    used = set(sites.values()); A, B = sites[a], sites[b]
    near = {}
    def ok(p):
        if p not in near:
            near[p] = nb(p) & used
        return p not in used
    frontier, parent = [p for p in nb(A) if ok(p) and near[p] == {A}], {}
    for p in frontier:
        parent[p] = A
    for _ in range(max_len):
        nxt = []
        for p in sorted(frontier):
            for q in sorted(nb(p)):
                if q in parent or not ok(q):
                    continue
                if near[q] == {B}:
                    path = [q, p]
                    while parent[path[-1]] != A:
                        path.append(parent[path[-1]])
                    return path[::-1]
                if not near[q]:
                    parent[q] = p; nxt.append(q)
        frontier = nxt
        if not frontier:
            return None
    return None


def place_ring(M, c=4, tries=60, gap=(5, 5)):
    """One placed wheel copied M times around a 2-row loop, then relay chains routed between consecutive hubs."""
    for seed in range(tries):
        pos = G.place(wheel(c), seconds=5, seed=seed)
        hx, hy = pos["y0"]
        xs, ys = zip(*pos.values()); w, h = max(xs) - min(xs) + gap[0], max(ys) - min(ys) + gap[1]
        half = M // 2
        cell = [(i, 0) for i in range(half)] + [(i, 1) for i in range(half - 1, -1, -1)]
        sites = {}
        for b, (i, j) in enumerate(cell):
            for n, (x, y) in pos.items():
                m = f"y{b}" if n == "y0" else f"{n[0]}{b * c + int(n[1:])}"
                sites[m] = (x + i * w, y + j * h)
        edges = [e for b in range(M) for e in wheel(c, b, b * c)]
        chains = []
        for b in range(M):
            a, z = f"y{b}", f"y{(b + 1) % M}"
            path = route(sites, a, z)
            if path is None:
                break
            names = [a]
            for k, p in enumerate(path):
                sites[f"r{b}_{k}"] = p; names.append(f"r{b}_{k}")
            names.append(z); chains.append(len(names) - 1)
            edges += list(zip(names, names[1:]))
        else:
            want = {G.edge(sites[u], sites[v]) for u, v in edges}
            cert = G.certificate(list(sites.values()), want)
            return dict(seed=seed, cert=cert, chains=chains, sites=sites, edges=edges)
    return None
