"""tr.py -> tr2.py: adds pair sources c- (corpus pairs) and x- (half corpus, half teacher)."""
from pathlib import Path
C = Path(__file__).resolve().parent; s = (C / "tr.py").read_text(encoding="utf8")
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep("from pipe import dev_set", "from pipe import dev_set, Pairs\nPP = Pairs(V)")
rep("def chunk(qi):", "def chunk(qi, src='t'):")
rep("x = np.concatenate([v[:, None], np.searchsorted(cn, r.random((n, KN))).clip(0, V - 1)], 1);", """ng = np.searchsorted(cn, r.random((n, KN))).clip(0, V - 1)
    if src != 't': cp = PP.draw(r, n); u = np.arange(n) % 2 == 0 if src == 'x' else np.ones(n, bool); w = np.where(u, cp[:, 0], w); v = np.where(u, cp[:, 1], v); ng = np.where(u[:, None], PP.negatives(r, (n, KN)), ng)
    x = np.concatenate([v[:, None], ng], 1);""")
rep('    if mode in ("pca"', "    src = 't'\n    if mode[:2] in ('c-', 'x-'): src, mode = mode[0], mode[2:]\n    if mode in (\"pca\"")
rep("(*chunk(q),", "(*chunk(q, src),")
rep('mode in ("w2v", "pca")), ', 'mode[-3:] in ("w2v", "pca")), ') if s.count('mode in ("w2v", "pca")), ') else rep('mode in ("w2v", "pca"))', 'mode[-3:] in ("w2v", "pca"))')
(C / "tr2.py").write_text(s, encoding="utf8"); print("ok")
