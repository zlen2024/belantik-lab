"""Frozen v4 on the nine seen benchmarks. Exploratory report only."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_gaussian_comparison as A

OUT = A.ROOT / 'experiments/w2e/v4_e1b'


def main():
    path = OUT / 'old_benchmarks.json'
    if path.exists():
        raise SystemExit(f'Refusing to overwrite {path}')
    words = json.loads((A.ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))
    index = {w: i for i, w in enumerate(words)}
    fields = np.load(OUT / 'selected_fields.npz')['fields']
    old = {r['benchmark']: r for r in json.loads((A.BENCH / 'results.json').read_text())['results']}
    out = []
    for name, rows in A.load_sets().items():
        rows = [r for r in rows if r[0] in index and r[1] in index]
        if len(rows) != old[name]['common_pairs']:
            raise ValueError(f'{name}: pair set differs from recorded')
        score = A.log_bc(fields[[index[r[0]] for r in rows]], fields[[index[r[1]] for r in rows]])
        o = old[name]
        out.append({'benchmark': name, 'n': len(rows), 'v4': 100 * A.spearman([r[2] for r in rows], score),
                    'v3': o['w2e_common'], 'sgns': o['local_sgns_common'], 'gaussian_best': o['paper_gaussian_best50']})
        print(name, {k: round(v, 2) for k, v in out[-1].items() if isinstance(v, float)})
    path.write_text(json.dumps(out, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
