"""Executable checks on the Z1 paper's ideal 2D offset graph (not a backend)."""
from __future__ import annotations

import hashlib
import json


def rotations(a, b):
    return {(a, b), (-b, a), (-a, -b), (b, -a)}


OFFSETS = set().union(*(rotations(*p) for p in ((1, 0), (2, 1), (2, 3), (4, 1))))


def edge(p, q):
    return tuple(sorted((p, q)))


def certificate(sites, intended_edges):
    unique = set(sites)
    assert len(unique) == len(sites), "overlapping sites"
    actual = {edge((x, y), (x + dx, y + dy))
              for x, y in unique for dx, dy in OFFSETS if (x + dx, y + dy) in unique}
    assert actual == intended_edges, {"missing": sorted(intended_edges - actual), "extra": sorted(actual - intended_edges)}
    degree = {site: 0 for site in unique}
    for p, q in actual:
        assert sum(p) % 2 != sum(q) % 2, "non-bipartite coupling"
        degree[p] += 1
        degree[q] += 1
    x, y = zip(*unique)
    serial = json.dumps(sorted(actual), separators=(",", ":")).encode()
    return {"sites": len(unique), "edges": len(actual), "max_used_degree": max(degree.values()),
            "spans": [max(x) - min(x) + 1, max(y) - min(y) + 1],
            "edge_digest": hashlib.sha256(serial).hexdigest()}


def main():
    pairs = [((6 * c, 6 * r), (6 * c, 6 * r + 1)) for c in range(16) for r in range(8)]
    matching = certificate([p for pair in pairs for p in pair], {edge(*pair) for pair in pairs})
    leaves = ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 1), (-2, -1))
    selector = certificate([(0, 0), *leaves], {edge((0, 0), p) for p in leaves})
    centers = (0, 0), (1, 4)
    paired = [((2, 1), (-1, 3)), ((-2, -1), (-3, 3)), ((4, 1), (3, 5)),
              ((-1, 0), (-1, 1)), ((2, 3), (2, 4)), ((1, 0), (0, 4))]
    intended = {edge(centers[side], pair[side]) for pair in paired for side in range(2)}
    intended.update(edge(*pair) for pair in paired)
    two_selectors = certificate([*centers, *(p for pair in paired for p in pair)], intended)
    all_edges = set()
    for c in range(7):
        for r in range(3):
            def translated(site):
                return site[0] + 3 + 12*c, site[1] + 1 + 11*r
            all_edges.update(edge(translated(p), translated(q)) for p, q in intended)
    all_edges.update({edge((0, 34), (0, 35)), edge((6, 34), (6, 35))})
    full_selector = certificate(sorted({p for e in all_edges for p in e}), all_edges)
    assert full_selector["sites"] == 298
    print(json.dumps({"pair_scoring_128": matching, "one_IB2_style_selector": selector,
                      "paired_IB2_style_selectors": two_selectors, "selector_scoring_128": full_selector}, indent=2))


if __name__ == "__main__":
    main()
