"""Checks behind the nine-benchmark comparison: readout, ranks, OOV and data identity."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'hf_release' / 'word2energy-v3'))
import audit_gaussian_comparison as A
from w2e import affinity

RESULTS = json.loads((A.BENCH / 'results.json').read_text())


def enumerated(a, b):
    states = np.array(list(itertools.product((-1, 1), repeat=len(a))))
    p, q = (np.exp(states @ h) / np.exp(states @ h).sum() for h in (a, b))
    return np.log(np.sqrt(p * q).sum())


def test_log_bc_matches_enumeration_and_release():
    rng = np.random.default_rng(1)
    for _ in range(20):
        a, b = rng.normal(0, .7, (2, 6))
        expected = enumerated(a, b)
        assert A.log_bc(a, b) == pytest.approx(expected, abs=1e-12)
        assert affinity(a, b) == pytest.approx(expected, abs=1e-12)


def test_identical_is_zero_distinct_negative_and_symmetric():
    a, b = np.random.default_rng(2).normal(0, .1, (2, 900))
    assert affinity(a, a) == pytest.approx(0, abs=1e-12)
    assert affinity(a, b) < 0
    assert affinity(a, b) == pytest.approx(affinity(b, a), abs=1e-15)


def test_spearman_with_ties_matches_scipy():
    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 5, (2, 200))
    assert A.spearman(a, b) == pytest.approx(spearmanr(a, b).statistic, abs=1e-12)
    assert list(A.ranks([10, 10, 5])) == [2.5, 2.5, 1]


def test_recorded_coverage_is_reproduced():
    vocab = set(json.loads((ROOT / 'hf_release/word2energy-v3/vocab.json').read_text(encoding='utf-8')))
    sets = A.load_sets()
    for row in RESULTS['results']:
        rows = sets[row['benchmark']]
        assert len(rows) == row['pairs']
        assert sum(a in vocab and b in vocab for a, b, _ in rows) == row['w2e_pairs']


def test_dataset_files_unchanged():
    for name, digest in RESULTS['files_sha256'].items():
        path = A.DATA / name
        if not path.exists():
            path = ROOT / 'experiments' / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
