"""Exploratory follow-up: MEN edition, unexposed-pair scores, untuned v3 + v2-wide sum."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_gaussian_comparison as A


def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True); args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f'Refusing to overwrite {args.out}')
    R = A.ROOT
    words = json.loads((R/'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8'))
    index = {w: i for i, w in enumerate(words)}
    v3 = load_file(str(R/'hf_release/word2energy-v3/model.safetensors'))['fields']
    wide = load_file(str(R/'hf_release/word2energy-v2/model-wide.safetensors'))['fields']
    sys.path.insert(0, str(R))
    from word_energy.w2e import qwen_distill as Q, wikilex as W
    data = W.load_stage(R/'experiments/w2e/wikilex_v1/wikilex_pairs.npz')
    q, cand = Q.lists(json.loads((R/'experiments/w2e/qwen_distill_v1/fit_teacher.json').read_text()), data)
    seen = {A.key(A.norm(words[a]), A.norm(words[b])) for a, row in zip(q, cand) for b in row[:Q.POS]}
    seen |= {A.key(A.norm(words[int(a)]), A.norm(words[int(b)])) for a, b in data['fit_pos']}
    sets = A.load_sets(); sets['MEN-txt'] = A.delim(A.DATA/'MEN.txt')
    out = []
    for name, rows in sets.items():
        rows = [r for r in rows if r[0] in index and r[1] in index]
        row = {'benchmark': name}
        for label, sub in (('all', rows), ('unexposed', [r for r in rows if A.key(r[0], r[1]) not in seen])):
            gold = [r[2] for r in sub]; l = [index[r[0]] for r in sub]; r_ = [index[r[1]] for r in sub]
            a, b = A.log_bc(v3[l], v3[r_]), A.log_bc(wide[l], wide[r_])
            row[label] = {'n': len(sub), 'v3': 100*A.spearman(gold, a), 'v2_wide': 100*A.spearman(gold, b),
                          'sum_v3_v2wide_1800spins': 100*A.spearman(gold, a+b)}
        out.append(row)
        print(name, {k: {m: round(v, 2) for m, v in row[k].items()} for k in ('all', 'unexposed')})
    args.out.write_text(json.dumps(out, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
