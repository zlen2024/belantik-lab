"""Independent audit of the nine-benchmark comparison. Read-only except for --out.

Re-implements parsing, log-BC and Spearman without importing the original
evaluator or w2e.py, then checks dataset editions, training-pair exposure and a
few controls (v2 checkpoints, cosine of the v3 fields).
"""
import argparse, csv, hashlib, json, sys, zipfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'experiments' / 'gaussian_benchmark'
DATA = BENCH / 'data'


def norm(w):
    return str(w).strip().lower()


def delim(path, sep=None):
    out = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        a, b, v = line.strip().split(sep)
        out.append((norm(a), norm(b), float(v)))
    return out


def jsonset(name):
    return [(norm(x['term1']), norm(x['term2']), float(x['value']))
            for x in json.loads((DATA / name).read_text(encoding='utf-8'))]


def load_sets():
    with zipfile.ZipFile(DATA / 'SimLex-999.zip') as z:
        text = z.read('SimLex-999/SimLex-999.txt').decode('utf-8-sig').splitlines()
    simlex = [(norm(r['word1']), norm(r['word2']), float(r['SimLex999']))
              for r in csv.DictReader(text, delimiter='\t')]
    return {
        'SimLex': simlex,
        'WordSim': delim(ROOT / 'experiments' / 'wordsim353_source.tsv'),
        'WordSim-S': delim(DATA / 'wordsim_similarity.txt'),
        'WordSim-R': delim(DATA / 'wordsim_relatedness.txt'),
        'MEN': jsonset('men3000.json'),
        'MC': jsonset('mc30.json'),
        'RG': delim(DATA / 'RG65.txt', ';'),
        'YP': jsonset('yp130.json'),
        'Rel-122': jsonset('rel122.json'),
    }


def ranks(x):
    """Average ranks for ties."""
    x = np.asarray(x, np.float64)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return ((ends - counts + 1 + ends) / 2)[inverse]


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def log_bc(a, b):
    """log sum_s sqrt(p_a(s) p_b(s)) over independent spins, E=-h.s, beta=1."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    lc = lambda h: np.logaddexp(h, -h) - np.log(2.0)
    return (lc((a + b) / 2) - (lc(a) + lc(b)) / 2).sum(axis=-1)


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def key(a, b):
    return tuple(sorted((a, b)))


def exposure(sets):
    """Benchmark word pairs (either order) that appear as training positives."""
    sys.path.insert(0, str(ROOT))
    from word_energy.w2e import qwen_distill as Q, wikilex as W
    words = [norm(w) for w in json.loads((ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))]
    data = W.load_stage(ROOT / 'experiments/w2e/wikilex_v1/wikilex_pairs.npz')
    record = json.loads((ROOT / 'experiments/w2e/qwen_distill_v1/fit_teacher.json').read_text())
    q, cand = Q.lists(record, data)
    groups = {
        'qwen_positive': {key(words[a], words[b]) for a, row in zip(q, cand) for b in row[:Q.POS]},
        'qwen_negative': {key(words[a], words[b]) for a, row in zip(q, cand) for b in row[Q.POS:]},
        'wikilex_positive': {key(words[int(a)], words[int(b)]) for a, b in data['fit_pos']},
    }
    return {name: {g: sum(key(a, b) in pairs for a, b, _ in rows) for g, pairs in groups.items()}
            for name, rows in sets.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f'Refusing to overwrite {args.out}')
    sets = load_sets()
    old = {r['benchmark']: r for r in json.loads((BENCH / 'results.json').read_text())['results']}

    vocab = json.loads((ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))
    index = {w: i for i, w in enumerate(vocab)}
    checkpoints = {
        'v3': 'hf_release/word2energy-v3/model.safetensors',
        'v2': 'hf_release/word2energy-v2/model.safetensors',
        'v2-wide': 'hf_release/word2energy-v2/model-wide.safetensors',
    }
    fields = {k: load_file(str(ROOT / v))['fields'] for k, v in checkpoints.items()}
    sg = np.load(ROOT / 'experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz', allow_pickle=False)
    sg_index = {str(w): i for i, w in enumerate(sg['vocab'])}
    sg_vectors = sg['vectors']

    exposed = exposure(sets)
    report = {'checkpoints': checkpoints, 'results': []}
    for name, rows in sets.items():
        common = [r for r in rows if all(w in index and w in sg_index for w in r[:2])]
        gold = [r[2] for r in common]
        left, right = [index[r[0]] for r in common], [index[r[1]] for r in common]
        row = {'benchmark': name, 'pairs': len(rows), 'common': len(common),
               'duplicate_unordered_pairs': len(rows) - len({key(a, b) for a, b, _ in rows}),
               'identical_word_pairs': sum(a == b for a, b, _ in rows),
               'oov': [[a, b] for a, b, _ in rows if not all(w in index and w in sg_index for w in (a, b))],
               'training_exposure': exposed[name]}
        for k, f in fields.items():
            row[k] = 100 * spearman(gold, log_bc(f[left], f[right]))
        row['v3_field_cosine'] = 100 * spearman(gold, cosine(fields['v3'][left], fields['v3'][right]))
        row['sgns'] = 100 * spearman(gold, cosine(sg_vectors[[sg_index[r[0]] for r in common]],
                                                  sg_vectors[[sg_index[r[1]] for r in common]]))
        row['delta_vs_recorded'] = {'v3': row['v3'] - old[name]['w2e_common'],
                                    'sgns': row['sgns'] - old[name]['local_sgns_common']}
        report['results'].append(row)

    editions = {}
    for label, text_name, json_name in (('MEN', 'MEN.txt', 'men3000.json'), ('MC', 'MC.txt', 'mc30.json')):
        path = DATA / text_name
        lines = [l.replace(';', ' ').replace(',', ' ').split() for l in
                 path.read_text(encoding='utf-8-sig').splitlines() if l.strip() and not l.startswith('#')]
        # MEN.txt tags each word with a part of speech (sun-n); strip it.
        a = {key(norm(l[0]).split('-')[0], norm(l[1]).split('-')[0]): float(l[2]) for l in lines if len(l) >= 3}
        b = {key(x, y): v for x, y, v in jsonset(json_name)}
        shared = sorted(a.keys() & b.keys())
        editions[label] = {'txt_pairs': len(a), 'json_pairs': len(b), 'shared': len(shared),
                           'gold_spearman': spearman([a[k] for k in shared], [b[k] for k in shared]) if shared else None}
    report['dataset_editions'] = editions
    ws = {key(a, b) for a, b, _ in sets['WordSim']}
    s, r = ({key(a, b) for a, b, _ in sets[n]} for n in ('WordSim-S', 'WordSim-R'))
    report['overlap'] = {'S_and_R': len(s & r), 'S_in_WordSim': len(s & ws), 'R_in_WordSim': len(r & ws),
                         'MC_in_RG': len({key(a, b) for a, b, _ in sets['MC']} & {key(a, b) for a, b, _ in sets['RG']})}
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for row in report['results']:
        print(row['benchmark'], row['common'],
              ' '.join(f"{k}={row[k]:.2f}" for k in ('v3', 'v3_field_cosine', 'v2', 'v2-wide', 'sgns')),
              'delta', {k: f'{v:.1e}' for k, v in row['delta_vs_recorded'].items()},
              'dup', row['duplicate_unordered_pairs'], 'exposure', row['training_exposure'])
    print(json.dumps({'editions': editions, 'overlap': report['overlap']}))


if __name__ == '__main__':
    main()
