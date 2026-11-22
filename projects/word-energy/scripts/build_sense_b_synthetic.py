"""Pindaan 9 R3 generator: synthetic windows with known senses (spec frozen in Pindaan 9 §9.3, commit c1ec606).

  300 cue words, 30 centers, seed 20261130.
  groups  : centers 0-9 one sense; 10-19 two senses 50:50; 20-29 two senses 90:10 (sense 0 = .9).
  sense   : topic set of 30 cues drawn uniformly without replacement; cue distribution
            .8 uniform over the topic set + .2 background Zipf(1) over all 300 cues (ranks = seeded permutation).
  windows : 600 TRAIN and 300 EVAL occurrences per center; k uniform in {2,3,4}; cues iid from the occurrence's sense;
            every occurrence is its own document.
  oracle  : true prevalences and cue distributions are stored so the generator posterior can be computed.
"""
from pathlib import Path
import json, sys, tempfile
import mlflow, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from word_energy.text8_development import sha_array
from word_energy.tracking import RunContract, log_contract, tracking_uri

SEED = 20261130; N_CUES = 300; N_CENTERS = 30; TOPIC = 30; N_TRAIN = 600; N_EVAL = 300


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    rank = rng.permutation(N_CUES) + 1; bg = (1.0/rank)/(1.0/rank).sum()
    prev = np.zeros((N_CENTERS, 2)); dist = np.zeros((N_CENTERS, 2, N_CUES)); group = np.zeros(N_CENTERS, np.int64)
    for w in range(N_CENTERS):
        group[w] = w//10; prev[w] = [1, 0] if group[w] == 0 else [.5, .5] if group[w] == 1 else [.9, .1]
        for s in range(2):
            topic = rng.choice(N_CUES, TOPIC, replace=False); d = .2*bg.copy(); d[topic] += .8/TOPIC; dist[w, s] = d
    data = {}
    for split, n in (('train', N_TRAIN), ('eval', N_EVAL)):
        C, Q, K, S = [], [], [], []
        for w in range(N_CENTERS):
            sense = (rng.random(n) >= prev[w, 0]).astype(np.int64); k = rng.integers(2, 5, size=n)
            for s, kk in zip(sense, k):
                cs = rng.choice(N_CUES, kk, p=dist[w, s]); C.append(w); Q.append(list(cs) + [-1]*(4 - kk)); K.append(kk); S.append(s)
        data[f'{split}_center'] = np.array(C, np.int64); data[f'{split}_cues'] = np.array(Q, np.int64)
        data[f'{split}_k'] = np.array(K, np.int64); data[f'{split}_sense'] = np.array(S, np.int64)
        data[f'{split}_doc'] = np.arange(len(C), dtype=np.int64)
    data['group'] = group; data['true_prev'] = prev; data['true_dist'] = dist
    return data


def main():
    data = generate(); mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    cfg = {'seed': SEED, 'n_cues': N_CUES, 'n_centers': N_CENTERS, 'topic_size': TOPIC, 'n_train_per_center': N_TRAIN, 'n_eval_per_center': N_EVAL,
           'groups': {'0-9': 'one sense', '10-19': 'two senses 50:50', '20-29': 'two senses 90:10'}, 'hashes': {k: sha_array(v) for k, v in data.items()}}
    with mlflow.start_run(run_name='sense-b-r3-synthetic-data') as run:
        mlflow.set_tag('model_family', 'sense_b_synthetic')
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'sense_b_synthetic', 'no model', 'token IDs', 'not applicable',
                     'seeded generator', SEED, 'synthetic', '600 train / 300 eval occurrences per center', 'no graph', 'synthetic known-sense generator (Pindaan 9 R3)'),
                     {k: v for k, v in cfg.items() if k != 'hashes'})
        mlflow.log_dict(cfg, 'config.json')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'windows.npz'; np.savez_compressed(p, **data); mlflow.log_artifact(str(p), 'dataset')
        mlflow.log_artifact(str(Path(__file__)), 'source_snapshot'); print('RUN', run.info.run_id)


if __name__ == '__main__':
    main()
