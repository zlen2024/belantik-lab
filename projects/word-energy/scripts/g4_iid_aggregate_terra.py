"""Prospective synthetic-IID stage aggregator; no experiment execution.

This is a software candidate, not the frozen G4 protocol or proof of calibration.
"""
from scripts.g4_ib2_trajectory_fixture_terra import replay_iid_arithmetic
from scripts.run_p38 import Host
from scripts.g4_atomic_fixture_terra import _encode, _strict_decode
from scripts.g4_manifest_fixture_terra import manifest_digest, manifest_matches
import hashlib
import re

SEEDS = (17, 29, 43)
REPLICATES = 80
STEPS = 8


def aggregate_fixture(records, *, campaign, manifest, trusted_manifest_sha):
    """Validate all 240 declared identities before counting genuine stops.

    The replay uses the fixed tiny synthetic fixture, not P38 checkpoints. A
    candidate pass here cannot imply a real-world false-positive rate.
    """
    if (type(campaign) is not int or not 0 <= campaign < 2**32 or not isinstance(records, list)
            or type(trusted_manifest_sha) is not str or not re.fullmatch(r'[0-9a-f]{64}', trusted_manifest_sha)):
        return {'status': 'invalid'}
    try:
        manifest = _strict_decode(_encode(manifest))
        if not manifest_matches(manifest, campaign) or manifest_digest(manifest) != trusted_manifest_sha:
            return {'status': 'invalid'}
    except (ValueError, TypeError, OverflowError, RecursionError):
        return {'status': 'invalid'}
    expected = {(seed, rep) for seed in SEEDS for rep in range(REPLICATES)}
    found = {}
    for record in records:
        if not isinstance(record, dict) or type(record.get('seed')) is not int or type(record.get('rep')) is not int:
            return {'status': 'invalid'}
        identity = (record['seed'], record['rep'])
        if identity not in expected or identity in found:
            return {'status': 'invalid'}
        try:
            encoded = _encode(record)
            found[identity] = (_strict_decode(encoded), hashlib.sha256(encoded).hexdigest())
        except (TypeError, ValueError, OverflowError, RecursionError):
            return {'status': 'invalid'}
    if set(found) != expected:
        return {'status': 'invalid'}
    failures = {seed: 0 for seed in SEEDS}
    reasons = {seed: {'gradient_fail': 0, 'update_fail': 0, 'trajectory_fail': 0} for seed in SEEDS}
    record_hashes = []
    host = Host()
    if not manifest_matches(manifest, campaign):
        return {'status': 'invalid'}
    for seed, rep in sorted(expected):
        record, record_hash = found[(seed, rep)]
        record_hashes.append({'seed': seed, 'rep': rep, 'sha256': record_hash})
        if not replay_iid_arithmetic(record, seed, campaign, expected_steps=STEPS, rep=rep, batch_size=16, _host=host):
            return {'status': 'invalid'}
        if record['status'] == 'fixture_stop':
            reason = record.get('candidate_decision')
            if not isinstance(reason, str) or reason not in reasons[seed]:
                return {'status': 'invalid'}
            failures[seed] += 1
            reasons[seed][reason] += 1
        elif record['status'] != 'fixture_complete':
            return {'status': 'invalid'}
    return {'status': 'iid_fixture_gate_pass' if all(x <= 2 for x in failures.values()) else 'iid_fixture_gate_fail',
            'campaign': campaign, 'manifest_sha256': trusted_manifest_sha, 'steps': STEPS, 'batch_size': 16, 'rng_schema': 2,
            'replicates_per_seed': REPLICATES, 'record_hashes': record_hashes, 'failures': {str(k): v for k, v in failures.items()},
            'reasons': {str(k): v for k, v in reasons.items()},
            'scope': 'unvalidated synthetic software stage; not research calibration'}
