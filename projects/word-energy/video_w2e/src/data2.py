"""Extra real data for the W2E deep-dive scenes -> build/data2.json. Run with the project .venv."""
import json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
R = Path(__file__).resolve().parents[2]; H = R / 'hf_release'; sys.path.insert(0, str(H / 'word2energy-v4'))
from w2e import affinity
Q = ['music', 'spring', 'happy', 'shut', 'doctor', 'car', 'rock', 'teaching']; out = {'near': {}}
voc = lambda v: json.loads((H / f'word2energy-{v}/vocab.json').read_text(encoding='utf-8'))
def top(s, i, w): s = s.copy(); s[i] = -9e9; return [w[k] for k in np.argsort(-s)[:8]]
# v1: exact 64-state visible marginals per block, selector summed out
w = voc('v1'); ix = {x: i for i, x in enumerate(w)}; W = load_file(str(H / 'word2energy-v1/model.safetensors')); h, a, J = W['visible_bias'], W['selector_bias'], W['selector_coupling']
S = np.array([[1 if i >> k & 1 else -1 for k in range(6)] for i in range(64)], np.float32)
def roots(r):
    l = np.einsum('nbi,si->nbs', h[r, :126].reshape(len(r), 21, 6), S) + np.logaddexp(x := a[r][:, :, None] + np.einsum('nbi,si->nbs', J[r], S), -x)
    l -= l.max(-1, keepdims=True); p = np.exp(l); f = h[r, 126:, None] * np.array([1, -1], np.float32); q = np.exp(f - np.logaddexp(f[..., :1], f[..., 1:]))
    return np.sqrt(p / p.sum(-1, keepdims=True)), np.sqrt(q)
qi = np.array([ix[x] for x in Q]); B, F = roots(qi); sc = np.empty((len(Q), len(w)), np.float32)
for s in range(0, len(w), 8192):
    b, f = roots(np.arange(s, min(s + 8192, len(w)))); sc[:, s:s + len(b)] = (np.log(np.einsum('qbs,nbs->qnb', B, b)).sum(-1) + np.log(np.einsum('qbs,nbs->qnb', F, f)).sum(-1))
for k, x in enumerate(Q): out['near'][f'v1:{x}'] = top(sc[k], qi[k], w)
g = json.loads((H / 'word2energy-v1/pair_graph.json').read_text()); out['v1graph'] = {'xy': g['coordinates'], 'edges': g['edges'], 'color': g['color']}
out['v1J'] = np.round(J[ix['music'], 0], 3).tolist(); out['v1a'] = round(float(a[ix['music'], 0]), 3); out['v1h'] = np.round(h[ix['music'], :6], 3).tolist()
for tag, f in (('v2w', 'word2energy-v2/model-wide'), ('v2', 'word2energy-v2/model'), ('v3', 'word2energy-v3/model'), ('v4b', 'word2energy-v4/model-base'), ('v4', 'word2energy-v4/model')):
    w = voc(tag[:2]); ix = {x: i for i, x in enumerate(w)}; X = load_file(str(H / f'{f}.safetensors'))['fields']
    for x in Q: out['near'][f'{tag}:{x}'] = top(np.concatenate([affinity(X[ix[x]], X[i:i + 16384]) for i in range(0, len(X), 16384)]), ix[x], w)
    if tag == 'v4':
        m, j, b = (X[ix[x]].astype(float) for x in ('music', 'jazz', 'banana')); d = lambda p, q: -.5 * np.log1p((np.sinh((p - q) / 2) / np.cosh((p + q) / 2)) ** 2)
        out['run'] = {n: np.round(np.exp(np.cumsum(d(m, q)))[::10], 4).tolist() for n, q in (('jazz', j), ('banana', b))}
        out['block'] = {n: np.round([d(m, q)[i:i + 300].sum() for i in (0, 300, 600)], 4).tolist() for n, q in (('jazz', j), ('banana', b))}
        i6 = np.argsort(-np.abs(m))[:6]; out['six'] = {n: np.round(v[i6], 3).tolist() for n, v in (('music', m), ('jazz', j), ('banana', b))}
        rng = np.random.default_rng(17); out['samp'] = {}; pr = lambda v: 1 / (1 + np.exp(-2 * v))
        for N in (100, 1000, 10000, 100000):       # NumPy draw of independent spins, plug-in overlap; an illustration, not THRML
            e = []
            for _ in range(200):
                p = [rng.binomial(N, pr(v)) / N for v in (m, j, b)]; bc = lambda x, y: np.log(np.sqrt(x * y) + np.sqrt((1 - x) * (1 - y))).sum(); e.append([np.exp(bc(p[0], p[1])), np.exp(bc(p[0], p[2]))])
            e = np.array(e); out['samp'][N] = [round(float(x), 4) for x in (*e.mean(0), *e.std(0), (e[:, 0] > e[:, 1]).mean())]
(R / 'video_w2e/build/data2.json').write_text(json.dumps(out))
for k, v in out['near'].items(): print(k, ', '.join(v))
for k in ('v1J', 'v1a', 'v1h', 'block', 'six', 'samp'): print(k, out[k])
print({k: [v[i] for i in (0, 30, 60, 89)] for k, v in out['run'].items()})
