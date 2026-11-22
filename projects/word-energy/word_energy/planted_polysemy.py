"""Planted-polysemy synthetic corpus for SENSE_MECHANISM_GATE_PROTOCOL.md §5.1.

Artificial grammar, not natural text. Each center word owns one (monosemous) or
two (polysemous) context clusters of opaque cue words. A window has exactly
2-4 cues; each cue comes from the window's sense cluster with probability
1-NOISE and otherwise from a shared noise pool. Sense labels are returned for
fit-only readout and evaluation only; model training must not read them.

Generator constants are frozen with the step-two commit. They may be revised
only on the basis of the cue-bag oracle and only before any model training;
each revision bumps GENERATOR_VERSION.
"""
import hashlib
import json
import numpy as np

GENERATOR_VERSION = 'planted-polysemy-v1'
SEED = 20261122
N_POLY = 20                 # polysemous centers (two senses each)
N_MONO = 20                 # monosemous centers (one sense)
CLUSTER_SIZE = 8            # cue words per sense cluster
N_NOISE_WORDS = 40          # shared noise cue pool
NOISE = .25                 # probability a cue position is drawn from the noise pool
WINDOWS = {'train': 60, 'validation': 20, 'test': 20}   # per (center, sense)
K_CHOICES = (2, 3, 4)


def _hash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def make_corpus():
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1]))
    n_centers = N_POLY + N_MONO
    senses_per_center = [2]*N_POLY + [1]*N_MONO
    vocab = [f'center_{i:02d}' for i in range(n_centers)]
    clusters = []                                    # clusters[c][sense] -> array of cue ids
    for c, n_sense in enumerate(senses_per_center):
        clusters.append([])
        for s in range(n_sense):
            start = len(vocab)
            vocab += [f'cue_{c:02d}_{s}_{j}' for j in range(CLUSTER_SIZE)]
            clusters[c].append(np.arange(start, start+CLUSTER_SIZE))
    noise_start = len(vocab); vocab += [f'noise_{j:02d}' for j in range(N_NOISE_WORDS)]
    noise_ids = np.arange(noise_start, noise_start+N_NOISE_WORDS)
    splits = {}
    for split, n_win in WINDOWS.items():
        center, sense, k, cues, from_cluster = [], [], [], [], []
        for c, n_sense in enumerate(senses_per_center):
            for s in range(n_sense):
                made = 0
                while made < n_win:
                    kk = int(rng.choice(K_CHOICES))
                    noisy = rng.random(kk) < NOISE
                    row = np.where(noisy, rng.choice(noise_ids, kk), rng.choice(clusters[c][s], kk))
                    if len(set(row.tolist())) < 2:
                        continue                         # same >=2-unique rule as SemCor collect
                    center.append(c); sense.append(s); k.append(kk)
                    cues.append(np.pad(row, (0, 4-kk), constant_values=-1)); from_cluster.append(int((~noisy).sum()))
                    made += 1
        splits[split] = {'center': np.array(center), 'sense': np.array(sense), 'k': np.array(k),
                         'cues': np.stack(cues), 'cluster_cues': np.array(from_cluster)}
    config = {'version': GENERATOR_VERSION, 'seed': SEED, 'n_poly': N_POLY, 'n_mono': N_MONO,
              'cluster_size': CLUSTER_SIZE, 'n_noise_words': N_NOISE_WORDS, 'noise': NOISE,
              'windows_per_center_sense': WINDOWS, 'k_choices': list(K_CHOICES), 'vocab_size': len(vocab)}
    hashes = {f'{split}.{name}': _hash(arr) for split, d in splits.items() for name, arr in d.items()}
    hashes['vocabulary'] = hashlib.sha256(json.dumps(vocab, separators=(',', ':')).encode()).hexdigest()
    return {'config': config, 'vocabulary': vocab, 'n_centers': n_centers, 'polysemous': np.arange(N_POLY),
            'monosemous': np.arange(N_POLY, n_centers), 'clusters': clusters, 'noise_ids': noise_ids,
            'splits': splits, 'hashes': hashes}


GENERATOR_V2 = 'planted-polysemy-v2-shared'
V2_N_POLY_CANDIDATES = (8, 6, 4)


def make_corpus_v2(n_poly):
    """Pindaan 3: each sense cluster of a polysemous center is also the only cluster of its own
    monosemous anchor (2*n_poly anchors), so predicting the center requires separating senses.
    Other constants as v1. Center ids: poly 0..n_poly-1, anchor of (w, s) = n_poly + 2w + s."""
    if n_poly not in V2_N_POLY_CANDIDATES:
        raise ValueError('n_poly outside the frozen candidate set')
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, n_poly]))
    n_anchor = 2*n_poly; n_centers = n_poly + n_anchor
    vocab = [f'center_{i:02d}' for i in range(n_poly)] + [f'anchor_{w:02d}_{s}' for w in range(n_poly) for s in range(2)]
    anchor_cl = []
    for a in range(n_anchor):
        start = len(vocab); vocab += [f'cue_a{a:02d}_{j}' for j in range(CLUSTER_SIZE)]
        anchor_cl.append(np.arange(start, start+CLUSTER_SIZE))
    clusters = [[anchor_cl[2*w], anchor_cl[2*w+1]] for w in range(n_poly)] + [[c] for c in anchor_cl]
    noise_start = len(vocab); vocab += [f'noise_{j:02d}' for j in range(N_NOISE_WORDS)]
    noise_ids = np.arange(noise_start, noise_start+N_NOISE_WORDS)
    splits = {}
    for split, n_win in WINDOWS.items():
        center, sense, k, cues, from_cluster = [], [], [], [], []
        for c in range(n_centers):
            for s, cl in enumerate(clusters[c]):
                made = 0
                while made < n_win:
                    kk = int(rng.choice(K_CHOICES)); noisy = rng.random(kk) < NOISE
                    row = np.where(noisy, rng.choice(noise_ids, kk), rng.choice(cl, kk))
                    if len(set(row.tolist())) < 2:
                        continue
                    center.append(c); sense.append(s); k.append(kk)
                    cues.append(np.pad(row, (0, 4-kk), constant_values=-1)); from_cluster.append(int((~noisy).sum()))
                    made += 1
        splits[split] = {'center': np.array(center), 'sense': np.array(sense), 'k': np.array(k),
                         'cues': np.stack(cues), 'cluster_cues': np.array(from_cluster)}
    config = {'version': GENERATOR_V2, 'seed': SEED, 'n_poly': n_poly, 'n_anchor': n_anchor, 'cluster_size': CLUSTER_SIZE,
              'n_noise_words': N_NOISE_WORDS, 'noise': NOISE, 'windows_per_center_sense': WINDOWS, 'k_choices': list(K_CHOICES),
              'vocab_size': len(vocab)}
    hashes = {f'{split}.{name}': _hash(arr) for split, d in splits.items() for name, arr in d.items()}
    hashes['vocabulary'] = hashlib.sha256(json.dumps(vocab, separators=(',', ':')).encode()).hexdigest()
    return {'config': config, 'vocabulary': vocab, 'n_centers': n_centers, 'polysemous': np.arange(n_poly),
            'monosemous': np.arange(n_poly, n_centers), 'clusters': clusters, 'anchor_clusters': anchor_cl,
            'noise_ids': noise_ids, 'splits': splits, 'hashes': hashes}


def window_cues(split, i):
    """Cue ids of window i without padding."""
    row = split['cues'][i]
    return row[row >= 0].tolist()


def training_view(corpus, split='train'):
    """Label-free arrays for model training: (center, cues, k). Sense labels are excluded."""
    d = corpus['splits'][split]
    return {'center': d['center'].copy(), 'cues': d['cues'].copy(), 'k': d['k'].copy()}


def pair_view(corpus, split='train'):
    """Arm H: one (center, cue) pair per cue occurrence, k=1, no /k normalisation."""
    d = corpus['splits'][split]
    pairs = [(int(c), int(u)) for c, row in zip(d['center'], d['cues']) for u in row if u >= 0]
    return np.array(pairs, dtype=np.int64)
