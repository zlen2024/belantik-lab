"""v5: add a Google News word2vec block under the v3/v4 hardware-shape rules (W2E_V5_GNEWS_PROTOCOL.md)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import audit_gaussian_comparison as A
from w2e_v4_e1 import CLEAN, DEV, top_right
from w2e_v4_e1b import rotation
from word_energy.w2e import wikilex as W

BIN = ROOT / 'data/word2vec_gnews/GoogleNews-vectors-negative300.bin'
OUT = ROOT / 'experiments/w2e/v5_gnews'
FINAL = ('final_simverb', 'final_mturk771', 'final_rw')


def extract(words):
    """Rows of the Google News binary for our vocabulary: exact token, else capitalised."""
    cache = OUT / 'gnews_rows.npz'
    if cache.exists():
        z = np.load(cache)
        return z['vectors'], z['found']
    exact = {w: i for i, w in enumerate(words)}
    capital = {w.capitalize(): i for i, w in enumerate(words)}
    vectors = np.zeros((len(words), 300), np.float32)
    found = np.zeros(len(words), np.int8)  # 2 exact, 1 capitalised
    with BIN.open('rb', buffering=1 << 24) as f:
        count, dim = map(int, f.readline().split())
        assert dim == 300
        for _ in range(count):
            token = bytearray()
            while True:
                c = f.read(1)
                if c == b' ':
                    break
                if c != b'\n':
                    token += c
            raw = f.read(1200)
            word = token.decode('utf-8', 'replace')
            if word in exact:
                i, level = exact[word], 2
            elif word in capital:
                i, level = capital[word], 1
            else:
                continue
            if level > found[i]:
                vectors[i], found[i] = np.frombuffer(raw, '<f4'), level
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, vectors=vectors, found=found)
    return vectors, found


def main():
    if (OUT / 'result.json').exists():
        raise SystemExit('Refusing to overwrite result.json')
    words = json.loads((ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))
    index = {w: i for i, w in enumerate(words)}
    v3 = load_file(str(ROOT / 'hf_release/word2energy-v3/model.safetensors'))['fields'].astype(np.float64)
    wide = load_file(str(ROOT / 'hf_release/word2energy-v2/model-wide.safetensors'))['fields'].astype(np.float64)
    V = v3[:, np.any(v3 != 0, axis=0)]
    fit = W.load_stage(ROOT / 'experiments/w2e/wikilex_v1/wikilex_pairs.npz')['fit_allowed']

    raw, found = extract(words)
    present = found > 0
    G = raw.astype(np.float64)
    G[present] /= np.linalg.norm(G[present], axis=1, keepdims=True)
    train = fit & present
    ridge = np.linalg.solve(wide[train].T @ wide[train] + np.eye(900), wide[train].T @ G[train])
    G[~present] = wide[~present] @ ridge
    G = 0.866 * G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    print('GNEWS coverage', int(present.sum()), 'of', len(words), flush=True)

    sg = np.load(ROOT / 'experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz', allow_pickle=False)
    in_sgns = {str(w) for w in sg['vocab']}

    def pairs(rows):
        rows = [r for r in rows if all(w in index and w in in_sgns for w in r[:2])]
        return ([index[r[0]] for r in rows], [index[r[1]] for r in rows], np.array([r[2] for r in rows]))

    def clean(name):
        lines = (CLEAN / f'{name}.tsv').read_text(encoding='utf-8').splitlines()
        return pairs([(a, b, float(v)) for a, b, v in (l.split('\t') for l in lines)])

    sets = {n: clean(n) for n in (*DEV, *FINAL)}
    sets.update({n: pairs(rows) for n, rows in A.load_sets().items()})

    wide_basis = top_right(wide[fit], 600)
    v_basis = top_right(V[fit], 600)
    g_block = G @ rotation(300)
    v_blocks = {600: V @ v_basis @ rotation(600), 300: V @ v_basis[:, :300] @ rotation(300), 0: V[:, :0]}
    w_blocks = {0: wide[:, :0], 300: wide @ wide_basis[:, :300] @ rotation(300), 600: wide @ wide_basis @ rotation(600)}

    def fields(cfg, rows=slice(None)):
        nv, lw, lg = cfg
        return np.concatenate([v_blocks[nv][rows], lw * w_blocks[600 - nv][rows], lg * g_block[rows]], axis=1)

    def score(cfg, name):
        l, r, gold = sets[name]
        return 100 * A.spearman(gold, A.log_bc(fields(cfg, l), fields(cfg, r)))

    top_v = {k: float(np.abs(v).max()) if v.size else 0.0 for k, v in v_blocks.items()}
    top_w = {k: float(np.abs(v).max()) if v.size else 0.0 for k, v in w_blocks.items()}
    top_g = float(np.abs(g_block).max())
    grid = []
    for nv in (600, 300, 0):
        for lw in ((0.0,) if nv == 600 else (0.5, 1.0)):
            for lg in (0.5, 1.0, 2.0):
                cfg = (nv, lw, lg)
                top = max(top_v[nv], lw * top_w[600 - nv], lg * top_g)
                row = {'v3_spins': nv, 'wide_spins': 600 - nv, 'gnews_spins': 300, 'lambda_wide': lw,
                       'lambda_gnews': lg, 'max_abs_field': top, 'eligible': top <= .5}
                if row['eligible']:
                    row.update({n: score(cfg, n) for n in DEV})
                    row['mean'] = float(np.mean([row[n] for n in DEV]))
                grid.append(row)
                print(cfg, {k: round(row[k], 2) for k in ('max_abs_field', 'mean', 'dev_mturk287') if k in row}, flush=True)

    eligible = [r for r in grid if r['eligible']]
    picks = {'v5': max(eligible, key=lambda r: r['mean']), 'v5r': max(eligible, key=lambda r: r['dev_mturk287'])}
    result = {'gnews_bytes': BIN.stat().st_size, 'coverage': int(present.sum()),
              'exact': int((found == 2).sum()), 'grid': grid, 'picks': picks, 'scores': {}}
    for name, (l, r, gold) in sets.items():
        row = {'n': len(gold), 'gnews_cosine': 100 * A.spearman(gold, A.cosine(G[l], G[r])),
               'gnews_oov_pairs': int(sum(not (present[a] and present[b]) for a, b in zip(l, r)))}
        for arm, p in picks.items():
            row[arm] = score((p['v3_spins'], p['lambda_wide'], p['lambda_gnews']), name)
        result['scores'][name] = row
        print(name, {k: round(v, 2) for k, v in row.items()}, flush=True)

    for arm, p in picks.items():
        h = fields((p['v3_spins'], p['lambda_wide'], p['lambda_gnews'])).astype(np.float32)
        np.savez(OUT / f'{arm}_fields.npz', fields=h)
        result[f'{arm}_fields_sha256'] = hashlib.sha256((OUT / f'{arm}_fields.npz').read_bytes()).hexdigest()
    (OUT / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')

    import mlflow
    mlflow.set_tracking_uri('sqlite:///' + (ROOT / 'tracking/mlflow.db').as_posix())
    mlflow.set_experiment('word2energy-v5-gnews')
    with mlflow.start_run(run_name='dev_selection') as run:
        mlflow.set_tags({'execution_tier': 'classical_reference', 'device_class': 'cpu_gpu_simulator',
                         'model_family': 'unary Ising', 'graph': '900 spins, degree 0', 'status': 'exploratory'})
        mlflow.log_params({f'{a}.{k}': p[k] for a, p in picks.items()
                           for k in ('v3_spins', 'wide_spins', 'lambda_wide', 'lambda_gnews')})
        for name, row in result['scores'].items():
            for k, v in row.items():
                mlflow.log_metric(f'{name}.{k}', v)
        for path in (OUT / 'result.json', ROOT / 'notes/W2E_V5_GNEWS_PROTOCOL.md', Path(__file__)):
            mlflow.log_artifact(str(path))
        print('MLFLOW', run.info.run_id)


if __name__ == '__main__':
    main()
