"""Real fields, overlaps and a Z1 gadget placement for the video -> build/data.json. Run with the project .venv."""
import itertools, json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / 'scripts'), str(R / 'hf_release/word2energy-v4')]
from w2e import affinity
from w2e_z1_layout import OFFSETS
words = json.loads((R / 'hf_release/word2energy-v4/vocab.json').read_text(encoding='utf-8')); ix = {w: i for i, w in enumerate(words)}
pick = ['music', 'jazz', 'banana', 'bank', 'river', 'money']; out = {'words': {}, 'near': {}}
for ver in ('v3', 'v4'):
    h = load_file(str(R / f'hf_release/word2energy-{ver}/model.safetensors'))['fields']
    if ver == 'v4':
        for w in pick: out['words'][w] = [round(float(x), 5) for x in h[ix[w]]]
        out['pairs'] = {f'{a}-{b}': round(float(np.exp(affinity(h[ix[a]], h[[ix[b]]])[0])), 4) for a, b in itertools.combinations(pick, 2)}
    for w in ('music', 'happy', 'car'):
        s = np.concatenate([affinity(h[ix[w]], h[i:i + 8192]) for i in range(0, len(h), 8192)]); s[ix[w]] = -9
        out['near'][f'{ver}:{w}'] = [words[i] for i in np.argsort(-s)[:8]]
leaves = [(-4, -1), (-3, 2), (-2, -3), (-2, -1), (-1, 0), (-1, 2)]
nb = lambda p: {(p[0] + a, p[1] + b) for a, b in OFFSETS}
assert all(l in nb((0, 0)) for l in leaves)
pairs = list(itertools.combinations(leaves, 2)); cand = [sorted((nb(a) & nb(b)) - {(0, 0), *leaves}, key=lambda p: abs(p[0]) + abs(p[1])) for a, b in pairs]; own = {}
def aug(i, seen):
    for c in cand[i]:
        if c in seen: continue
        seen.add(c)
        if c not in own or aug(own[c], seen): own[c] = i; return True
    return False
assert all(aug(i, set()) for i in range(15))
out['gadget'] = {'leaves': leaves, 'aux': [[list(c), pairs[i]] for c, i in own.items()]}
out['offsets'] = sorted(OFFSETS)
(R / 'video_w2e/build/data.json').write_text(json.dumps(out))
print(out['pairs']); print(out['near']); print(out['gadget'], len(own), len(OFFSETS))
