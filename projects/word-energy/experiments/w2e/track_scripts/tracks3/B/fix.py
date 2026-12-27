import pathlib
p=pathlib.Path(__file__).with_name("b.py"); s=p.read_text(encoding="utf8")
a='pr = 1 / (1 + np.exp(-(t.S[w, x] - soft[0]) / soft[1])); held = inA[w] & inA[x]; y = np.where(held, 0, r.random(pr.shape) < pr).astype(np.float32); x = np.where(held, w, x)   # held-out pairs are replaced by (w,w)=skip below'
b='held = (inA[w] & inA[x]) | (w == x); x = np.where(held, t.i[w, 0], x); pr = 1 / (1 + np.exp(-(t.S[w, x] - soft[0]) / soft[1])); y = (r.random(pr.shape) < pr).astype(np.float32)   # held-out pairs are replaced by the first listed neighbour of w'
if a in s: p.write_text(s.replace(a,b),encoding="utf8"); print("fixed")
else: print("already fixed:", b in s)
