"""Parse the four downloaded sets and drop overlapping pairs. Computes no model score.

A pair is dropped when its unordered word pair, or unordered morphological-family
pair (the Wikilex family ids), occurs in the nine old benchmarks, in the v3 or
Wikilex training positives, or (for final sets) in a dev set.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'similarity_v4'
CLEAN = RAW / 'clean'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import audit_gaussian_comparison as A
from word_energy.w2e import qwen_distill as Q, wikilex as W


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, sep, score_col):
    rows = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            v = line.split(sep)
            rows.append((A.norm(v[0]), A.norm(v[1]), float(v[score_col])))
    return rows


def main():
    if CLEAN.exists():
        raise SystemExit(f'Refusing to overwrite {CLEAN}')
    sources = {
        'dev_simverb': (RAW / 'simverb/x/data/SimVerb-500-dev.txt', '\t', 3, 500),
        'dev_mturk287': (RAW / 'mturk287/Mtruk.csv', ',', 2, 287),
        'final_simverb': (RAW / 'simverb/x/data/SimVerb-3000-test.txt', '\t', 3, 3000),
        'final_mturk771': (RAW / 'mturk771/MTURK-771.csv', ',', 2, 771),
        'final_rw': (RAW / 'rw/x/rw/rw.txt', '\t', 2, 2034),
    }
    words = [A.norm(w) for w in json.loads((ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))]
    data = W.load_stage(ROOT / 'experiments/w2e/wikilex_v1/wikilex_pairs.npz')
    index = {w: i for i, w in enumerate(words)}
    family = data['family_ids']

    def keys(a, b):
        fam = lambda w: int(family[index[w]]) if w in index else w
        return ('w', *sorted((a, b))), ('f', *sorted((fam(a), fam(b)), key=str))

    record = json.loads((ROOT / 'experiments/w2e/qwen_distill_v1/fit_teacher.json').read_text())
    q, cand = Q.lists(record, data)
    blocked = {'training': set(), 'old_benchmarks': set(), 'dev': set()}
    for a, row in zip(q, cand):
        for b in row[:Q.POS]:
            blocked['training'].update(keys(words[a], words[b]))
    for a, b in data['fit_pos']:
        blocked['training'].update(keys(words[int(a)], words[int(b)]))
    old = A.load_sets()
    old['MEN-txt'] = A.delim(A.DATA / 'MEN.txt')
    for rows in old.values():
        for a, b, _ in rows:
            blocked['old_benchmarks'].update(keys(a, b))

    CLEAN.mkdir()
    manifest = {}
    for name, (path, sep, col, expected) in sources.items():
        rows = read(path, sep, col)
        if len(rows) != expected:
            raise ValueError(f'{name}: {len(rows)} rows, expected {expected}')
        dropped = {k: 0 for k in blocked}
        kept, seen = [], set()
        for a, b, v in rows:
            pair = keys(a, b)
            reason = next((k for k, s in blocked.items() if any(p in s for p in pair)), None)
            if reason:
                dropped[reason] += 1
            elif pair[0] not in seen:
                seen.add(pair[0])
                kept.append((a, b, v))
        if name.startswith('dev'):
            for a, b, _ in rows:
                blocked['dev'].update(keys(a, b))
        out = CLEAN / f'{name}.tsv'
        with out.open('w', encoding='utf-8', newline='') as f:
            csv.writer(f, delimiter='\t', lineterminator='\n').writerows(kept)
        manifest[name] = {'source_sha256': sha(path), 'clean_sha256': sha(out), 'raw': len(rows),
                          'kept': len(kept), 'dropped': dropped,
                          'in_vocab': sum(a in index and b in index for a, b, _ in kept)}
        print(name, manifest[name]['raw'], manifest[name]['kept'], dropped, 'in_vocab', manifest[name]['in_vocab'])
    (CLEAN / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
