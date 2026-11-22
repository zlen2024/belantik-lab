"""Stage 2 SemCor inner-development evaluation, run ONCE (Pindaan 6).

Same 225/57 inner split, 146 targets and 1,279 rows as run 70f04e462a774756915b9fe0951c8686 (checked row by
row); the 70 outer-reserved SemCor files are never parsed. Per target, a ridge readout (alpha 1, intercept,
standardised, floor 1e-6) is fitted on inner-fit occurrences only. Features:
  Ising arms (gate-passing only): exact star posterior (64-d) at native g, at 1e-3 g (descriptive), at g=0;
  matched vector arms: mean context embedding (21-d);
  cue_ridge: raw normalised cue bag (no standardisation), as in the linear-readout draft.
Reports target-macro balanced accuracy over the 94 two-sense targets and paired document bootstrap
(2,000, seed 20261122) of each Ising seed minus its g=0, minus cue_ridge, minus its matched vector seed.
Usage: evaluate_sense_gate_stage2_semcor.py ARM [ARM ...]   (ARM in C, D)
"""
from pathlib import Path
import hashlib, json, sys, time, zipfile
import mlflow, numpy as np, sklearn
from mlflow.tracking import MlflowClient
from scipy.special import expit, softmax
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.evaluate_semcor_grouped_baselines import ARCHIVE, VOCAB_RUN, collect, key
from word_energy.sense_gate_readout import ridge_predict
from word_energy.sense_gate_training import SEEDS
from word_energy.star_posterior import StarPosterior, unary_logits
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

RUN_NAME = 'stage2-semcor-inner-dev-once'; SOURCE = '70f04e462a774756915b9fe0951c8686'; BASE = 'bd4c107ad9654a1288761a207dcd7d98'
MATCH = {'C': 'V0', 'D': 'V1'}; EPS = 1e-3


def semcor_rows(client, words):
    base = json.loads((artifact_dir(client, BASE)/'results.json').read_text()); oldrows = json.loads((artifact_dir(client, SOURCE)/'paired_rows.json').read_text())
    archive = ROOT/'data/semcor/semcor.zip'; assert sha256_file(archive) == ARCHIVE
    vocab = {w: i for i, w in enumerate(words)}
    with zipfile.ZipFile(archive) as z:
        names = [x for x in z.namelist() if '/tagfiles/' in x and x.endswith('.xml')]; assert len(names) == 352
        outer = sorted(names, key=lambda n: key('semcor-fit-v1:', n))[:282]; inner = sorted(outer, key=lambda n: key('semcor-inner-v1:', n))
        assert [key('semcor-inner-v1:', n) for n in inner[:225]] == base['inner_fit_document_hashes']
        assert [key('semcor-inner-v1:', n) for n in inner[225:]] == base['inner_validation_document_hashes']
        train = collect(z, inner[:225], vocab, set(words[:30])); val = collect(z, inner[225:], vocab, set(words[:30]))
    targets, rows = {}, []
    for word, senses in sorted(train.items()):
        qual = [(s, x) for s, x in senses.items() if len(x) >= 5 and len({a['doc'] for a in x}) >= 3]
        if len(qual) < 2:
            continue
        chosen = dict(sorted(qual, key=lambda p: (-len(p[1]), p[0]))[:2]); labels = sorted(chosen)
        ev = [(s, x) for s in labels for x in val.get(word, {}).get(s, [])]
        if not ev:
            continue
        begin = len(rows)
        for s, x in ev:
            rows.append({'word': word, 'sense': s, 'doc': hashlib.sha256(('semcor-doc-v1:'+x['doc']).encode()).hexdigest(), 'cue_count': len(x['cues'])})
        targets[word] = {'labels': labels, 'fit': [x for s in labels for x in chosen[s]], 'fit_y': np.array([i for i, s in enumerate(labels) for _ in chosen[s]]),
                         'val': [x for _, x in ev], 'idx': np.arange(begin, len(rows))}
    assert len(rows) == 1279 and len(targets) == 146 and len(oldrows) == 1279
    assert all(all(r[f] == o[f] for f in ('word', 'sense', 'doc', 'cue_count')) for r, o in zip(rows, oldrows))
    return targets, rows, base


def main(arms):
    start = time.monotonic(); mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name('word-energy-sense-mechanism-gate')
    if client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{RUN_NAME}'"):
        raise SystemExit('SemCor stage-2 evaluation already run; refusing to run again')
    words = json.loads((artifact_dir(client, VOCAB_RUN)/'config.json').read_text())['vocabulary']; vocab = {w: i for i, w in enumerate(words)}
    targets, rows, base = semcor_rows(client, words)
    truth = np.array([int(r['sense'] == targets[r['word']]['labels'][1]) for r in rows])
    preds = {'cue_ridge': np.zeros(len(rows), np.int8)}
    def bag(xs):
        a = np.zeros((len(xs), len(words)))
        for i, x in enumerate(xs):
            for c in x['cues']:
                a[i, c] += 1/len(x['cues'])
        return a
    for w, t in targets.items():
        preds['cue_ridge'][t['idx']] = ridge_predict(bag(t['fit']), t['fit_y'], bag(t['val']), False)
    sources = {}
    for arm in list(arms) + [MATCH[a] for a in arms]:
        for seed in SEEDS:
            run = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = 'stage2-{arm}-seed{seed}' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])[0]
            root = artifact_dir(client, run.info.run_id); res = json.loads((root/'results.json').read_text())
            if arm in ('C', 'D') and not res['gate_pass']:
                raise SystemExit(f'{arm} seed {seed} did not pass the stage-2 gates')
            cp = root/'results/checkpoint.npz'; assert sha256_file(cp) == res['checkpoint_sha256']
            with np.load(cp, allow_pickle=False) as z:
                p = {k: z[k] for k in z.files}
            sources[f'{arm}:{seed}'] = run.info.run_id
            if arm in ('C', 'D'):
                logits = unary_logits(p['biases'], p['internal']); g = 6.0*expit(float(p['strength']))*softmax(p['interaction'])
                for cond, gg in (('native', g), ('eps', EPS*g), ('zero', 0*g)):
                    model = StarPosterior(logits, gg, f'stage2-semcor-{arm}-{seed}-{cond}'); name = f'{arm}:{seed}:{cond}'; preds[name] = np.zeros(len(rows), np.int8)
                    for w, t in targets.items():
                        fit = model.batch([vocab[w]]*len(t['fit']), [x['cues'] for x in t['fit']]); ev = model.batch([vocab[w]]*len(t['val']), [x['cues'] for x in t['val']])
                        preds[name][t['idx']] = ridge_predict(fit, t['fit_y'], ev, True)
            else:
                emb = p['emb']; name = f'{arm}:{seed}'; preds[name] = np.zeros(len(rows), np.int8)
                for w, t in targets.items():
                    f = np.stack([emb[x['cues']].mean(0) for x in t['fit']]); e = np.stack([emb[x['cues']].mean(0) for x in t['val']])
                    preds[name][t['idx']] = ridge_predict(f, t['fit_y'], e, True)
    correct = {k: (v == truth).astype(np.int8) for k, v in preds.items()}
    balanced = [w for w, t in targets.items() if len(set(truth[t['idx']])) == 2]; assert len(balanced) == 94

    def metric(c, idx=None):
        weights = np.bincount(np.arange(len(rows)) if idx is None else idx, minlength=len(rows)); scores = []
        for w in balanced:
            ix = targets[w]['idx']; rec = []
            for label in (0, 1):
                ii = ix[truth[ix] == label]; tot = weights[ii].sum()
                if not tot:
                    break
                rec.append(float(np.dot(weights[ii], c[ii])/tot))
            if len(rec) == 2:
                scores.append(sum(rec)/2)
        return float(np.mean(scores)), len(scores)
    summary = {k: {'balanced': metric(v)[0], 'accuracy': float(v.mean())} for k, v in correct.items()}
    docs = sorted({r['doc'] for r in rows}); bydoc = {d: np.array([i for i, r in enumerate(rows) if r['doc'] == d]) for d in docs}
    rng = np.random.default_rng(20261122); comps = {}
    for arm in arms:
        for seed in SEEDS:
            for label, other in (('minus_zero', f'{arm}:{seed}:zero'), ('minus_cue_ridge', 'cue_ridge'), ('minus_vector', f'{MATCH[arm]}:{seed}')):
                comps[f'{arm}:{seed}:{label}'] = (f'{arm}:{seed}:native', other)
    boots = {k: [] for k in comps}; support = []
    for _ in range(2000):
        idx = np.concatenate([bydoc[d] for d in rng.choice(docs, size=len(docs), replace=True)])
        cache = {}
        for kname, (a, b) in comps.items():
            for m in (a, b):
                if m not in cache:
                    cache[m] = metric(correct[m], idx)
            boots[kname].append(cache[a][0]-cache[b][0])
        support.append(cache[comps[next(iter(comps))][0]][1])
    effects = {k: {'point': summary[a]['balanced']-summary[b]['balanced'], 'ci95': np.quantile(boots[k], [.025, .975]).tolist()} for k, (a, b) in comps.items()}
    result = {'arms': list(arms), 'sources': sources, 'rows': len(rows), 'targets': len(targets), 'balanced_targets': len(balanced), 'documents': len(docs),
              'summary': summary, 'paired_effects': effects, 'bootstrap_support_min_max': [min(support), max(support)],
              'reference_nb_context': base.get('context_nb_baseline', base.get('summary')), 'sklearn': sklearn.__version__, 'elapsed_seconds': time.monotonic()-start,
              'limitations': 'SemCor inner-dev reused many times (exploratory); 2 selected senses; WikiText-trained models; outer 70 files unopened; no THRML or hardware'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name=RUN_NAME) as run:
        mlflow.set_tags({'semcor_read': 'inner_fit_and_inner_validation', 'outer_reserved_read': 'false'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'stage2 Ising6 star and matched vector readouts on SemCor', 'see source runs',
                     'spins {-1,+1} / vectors', 'beta=1 absorbed', 'exact star posterior, ridge LSQR', 20261122, ARCHIVE,
                     '225 fit / 57 inner validation; outer 70 unopened', 'star 1 center + 2-4 leaves', result['limitations']), {k: v for k, v in result.items() if k != 'summary'})
        mlflow.log_dict(result, 'results.json')
        mlflow.log_dict([dict(r, correct={k: int(v[i]) for k, v in correct.items()}) for i, r in enumerate(rows)], 'paired_rows.json')
        mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id)
        print(json.dumps({'balanced': {k: round(v['balanced'], 4) for k, v in summary.items()}, 'effects': effects}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
