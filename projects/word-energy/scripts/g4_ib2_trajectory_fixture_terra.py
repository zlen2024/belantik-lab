"""Tiny, wholly synthetic IB2 trajectory fixture. NOT a research trainer.

No dataset, external service, sampler, filesystem writes or checkpoint loading.
Uses a tiny deterministic perturbation or synthetic IID binomial counts; there
is no PT sampler, calibration result or real dataset in this fixture.
"""
import json
import numpy as np
import optax
from scripts.g4_ib2_step_terra import compare_ib2_step
from scripts.g4_state_digest_terra import state_digest
from scripts.g4_rng_fixture_terra import synthetic_counts, replay_counts
from scripts.run_p38 import Host, posterior_rows, coef
from word_energy.ising_selector_b import init_params


def _oracle_record_valid(value):
    return isinstance(value, list) and bool(value) and all(
        type(x) in (int, float) and np.isfinite(x) and 0 <= x <= 1 for x in value)


def _synthetic_batch(batch_size):
    centers = np.arange(batch_size, dtype=np.int64) % 4
    cues = np.tile(np.array([[1, 2, -1, -1], [2, 3, -1, -1]], dtype=np.int64), (batch_size//2, 1))
    return centers, cues


def run_fixture(seed, *, steps=8, mode='oracle', campaign=None, rep=0, batch_size=2):
    if (type(seed) is not int or not 0 <= seed < 2**32 or type(steps) is not int or not 1 <= steps <= 8
            or mode not in ('oracle', 'iid') or (mode == 'oracle' and campaign is not None)
            or type(rep) is not int or not 0 <= rep < 2**32 or type(batch_size) is not int or batch_size not in (2, 16)
            or (mode == 'iid' and (type(campaign) is not int or not 0 <= campaign < 2**32))):
        raise ValueError('invalid fixture identity')
    host = Host()
    initial = init_params(seed, 4, 5, 'IB2')
    optimizer = optax.chain(optax.clip_by_global_norm(5), optax.adam(.01))
    candidate, reference = initial, initial
    cstate, rstate = optimizer.init(initial), optimizer.init(initial)
    centers, cues = _synthetic_batch(batch_size)
    ws, us, _ = posterior_rows(centers, cues[:, :2])
    weights = coef(len(centers))
    rows = []
    for step in range(steps):
        before_c, before_r = state_digest(candidate, cstate), state_digest(reference, rstate)
        r_c = host.r_exact(candidate, ws, us)
        r_r = host.r_exact(reference, ws, us)
        receipt = None
        if mode == 'iid':
            receipt = synthetic_counts('iid', seed, rep, step, r_c, campaign=campaign)
            estimates = np.asarray(receipt['payload']['counts'], dtype=np.float64) / 3200
        else:
            estimates = np.clip(r_c + 1e-8, 0, 1)
        candidate_step = compare_ib2_step(host, candidate, cstate, optimizer, ws, us, weights, estimates)
        if candidate_step['decision'] == 'invalid':
            return {'status': 'invalid', 'seed': seed, 'rep': rep, 'batch_size': batch_size, 'rows': rows}
        if candidate_step['decision'] != 'candidate_update_pass':
            if candidate_step['decision'] not in ('gradient_fail', 'update_fail'):
                return {'status': 'invalid', 'seed': seed, 'rep': rep, 'batch_size': batch_size, 'rows': rows}
            evidence = {k: candidate_step[k] for k in ('update_error', 'exact_update_norm', 'candidate_limit', 'max_coordinate_ratio') if k in candidate_step}
            if isinstance(candidate_step.get('gradient'), dict):
                evidence['absolute_error'] = candidate_step['gradient'].get('absolute_error')
            required = ['absolute_error'] + (['update_error', 'exact_update_norm', 'candidate_limit', 'max_coordinate_ratio'] if candidate_step['decision'] == 'update_fail' else [])
            if any(k not in evidence or not isinstance(evidence[k], (int, float)) or not np.isfinite(evidence[k]) or evidence[k] < 0 for k in required):
                return {'status': 'invalid', 'seed': seed, 'rep': rep, 'batch_size': batch_size, 'rows': rows}
            rows.append({'seed': seed, 'step': step, 'decision': candidate_step['decision'], 'evidence': evidence,
                         'oracle': r_c.tolist(), 'rng_receipt': receipt,
                         'candidate_before': before_c, 'reference_before': before_r,
                         'candidate_after': before_c, 'reference_after': before_r,
                         'did_update': False})
            return {'status': 'fixture_stop', 'seed': seed, 'rep': rep, 'batch_size': batch_size, 'rows': rows,
                    'candidate_decision': candidate_step['decision']}
        exact_grad = host.grad(reference, ws, us, r_r, weights)
        exact_update, next_rstate = optimizer.update(exact_grad, rstate, reference)
        next_reference = optax.apply_updates(reference, exact_update)
        next_candidate, next_cstate = candidate_step['next_pair']['params'], candidate_step['next_pair']['optimizer_state']
        delta = np.concatenate([(np.asarray(next_candidate[k])-np.asarray(next_reference[k])).ravel() for k in sorted(next_reference)])
        ref_flat = np.concatenate([np.asarray(next_reference[k]).ravel() for k in sorted(next_reference)])
        distance = float(np.linalg.norm(delta)); limit = max(.001, .01*float(np.linalg.norm(ref_flat)))
        if not np.isfinite(distance) or not np.isfinite(limit):
            return {'status': 'invalid', 'seed': seed, 'rep': rep, 'batch_size': batch_size, 'rows': rows}
        try:
            after_c = state_digest(next_candidate, next_cstate)
            after_r = state_digest(next_reference, next_rstate)
        except (ValueError, TypeError, OverflowError):
            return {'status': 'invalid', 'seed': seed, 'rep': rep, 'batch_size': batch_size, 'rows': rows}
        candidate, cstate = next_candidate, next_cstate
        reference, rstate = next_reference, next_rstate
        decision = 'trajectory_fail' if distance > limit else 'candidate_step_pass'
        rows.append({'seed': seed, 'step': step, 'decision': decision, 'did_update': True,
                     'oracle': r_c.tolist(), 'rng_receipt': receipt,
                     'candidate_before': before_c, 'reference_before': before_r,
                     'candidate_after': after_c, 'reference_after': after_r,
                     'gradient': candidate_step['gradient'], 'candidate_update_error': candidate_step['update_error'],
                     'exact_update_norm': candidate_step['exact_update_norm'], 'candidate_limit': candidate_step['candidate_limit'],
                     'max_coordinate_ratio': candidate_step['max_coordinate_ratio'], 'trajectory_distance': distance, 'trajectory_limit': limit})
        if decision == 'trajectory_fail':
            return {'status': 'fixture_stop', 'seed': seed, 'rep': rep, 'batch_size': batch_size, 'rows': rows, 'candidate_decision': decision}
    return {'status': 'fixture_complete', 'seed': seed, 'rep': rep, 'batch_size': batch_size, 'rows': rows,
            'scope': 'synthetic IB2 fixture; IID when requested; no PT or scientific verdict'}


def replay_fixture(record, seed, *, steps=8, mode='oracle', campaign=None, rep=0, batch_size=2):
    """Recompute toy fixture against separately supplied identity."""
    try:
        return json.dumps(record, sort_keys=True, allow_nan=False) == json.dumps(run_fixture(seed, steps=steps, mode=mode, campaign=campaign, rep=rep, batch_size=batch_size), sort_keys=True, allow_nan=False)
    except (ValueError, TypeError, OverflowError):
        return False


def verify_iid_receipts(record, seed, campaign, trusted_oracles, *, rep=0):
    """Recompute IID draws against separately supplied oracle arrays.

    This checks receipts only, not gradient/Adam/state replay, the source of
    the trusted oracles, stage completeness, or scientific calibration.
    """
    try:
        rows = record['rows']
        if (type(seed) is not int or type(rep) is not int or type(campaign) is not int or type(record.get('seed')) is not int
                or type(record.get('rep')) is not int or record['rep'] != rep or record['seed'] != seed
                or not isinstance(rows, list) or not rows or len(rows) != len(trusted_oracles)):
            return False
        for step, (row, expected_oracle) in enumerate(zip(rows, trusted_oracles)):
            if type(row['seed']) is not int or type(row['step']) is not int or row['seed'] != seed or row['step'] != step:
                return False
            if not _oracle_record_valid(row['oracle']) or not np.array_equal(np.asarray(row['oracle']), np.asarray(expected_oracle)):
                return False
            if not replay_counts(row['rng_receipt'], 'iid', seed, rep, step, expected_oracle, campaign=campaign):
                return False
        return True
    except (KeyError, ValueError, TypeError, OverflowError):
        return False


def replay_iid_arithmetic(record, seed, campaign, *, expected_steps, rep=0, batch_size=2, _host=None):
    """Recompute synthetic IID state transitions from saved counts.

    Uses the same IB2 and guard implementations as the fixture: this is an
    independent control flow, not an independently implemented math oracle.
    RNG identity is checked separately; no PT or multi-trajectory stage claim.
    """
    try:
        if (type(seed) is not int or type(rep) is not int or type(campaign) is not int or type(expected_steps) is not int
                or type(batch_size) is not int or batch_size not in (2, 16)
                or not 1 <= expected_steps <= 8 or type(record['seed']) is not int or record['seed'] != seed
                or type(record.get('rep')) is not int or record['rep'] != rep
                or type(record.get('batch_size')) is not int or record['batch_size'] != batch_size
                or not isinstance(record['rows'], list) or not 1 <= len(record['rows']) <= expected_steps):
            return False
        if (record['status'] not in ('fixture_complete', 'fixture_stop')
                or (record['status'] == 'fixture_complete' and 'candidate_decision' in record)):
            return False
        host = Host() if _host is None else _host
        initial = init_params(seed, 4, 5, 'IB2')
        optimizer = optax.chain(optax.clip_by_global_norm(5), optax.adam(.01))
        candidate, reference = initial, initial
        cs, rs = optimizer.init(initial), optimizer.init(initial)
        centers, cues4 = _synthetic_batch(batch_size)
        ws, us, _ = posterior_rows(centers, cues4[:, :2]); weights = coef(len(centers))
        for step, row in enumerate(record['rows']):
            if type(row['seed']) is not int or type(row['step']) is not int or row['seed'] != seed or row['step'] != step:
                return False
            before_c, before_r = state_digest(candidate, cs), state_digest(reference, rs)
            if row['candidate_before'] != before_c or row['reference_before'] != before_r:
                return False
            oracle = host.r_exact(candidate, ws, us)
            if not _oracle_record_valid(row['oracle']) or not np.array_equal(oracle, np.asarray(row['oracle'])) or not replay_counts(row['rng_receipt'], 'iid', seed, rep, step, oracle, campaign=campaign):
                return False
            exact_surrogate = host.grad(candidate, ws, us, oracle, weights)
            direct_loss_grad = host.autodiff(candidate, centers, cues4)
            if set(exact_surrogate) != set(direct_loss_grad) or any(
                not np.allclose(np.asarray(exact_surrogate[k]), np.asarray(direct_loss_grad[k]), rtol=1e-10, atol=1e-12)
                for k in exact_surrogate):
                return False
            counts = row['rng_receipt']['payload']['counts']
            trial = compare_ib2_step(host, candidate, cs, optimizer, ws, us, weights, np.asarray(counts, dtype=np.float64)/3200)
            if trial['decision'] != 'candidate_update_pass':
                if trial['decision'] not in ('gradient_fail', 'update_fail') or row['decision'] != trial['decision'] or row['did_update'] is not False:
                    return False
                if row['candidate_after'] != before_c or row['reference_after'] != before_r or step != len(record['rows'])-1:
                    return False
                for k in ('update_error', 'exact_update_norm', 'candidate_limit', 'max_coordinate_ratio'):
                    if k in trial and (type(row['evidence'].get(k)) not in (int, float) or row['evidence'].get(k) != trial[k]):
                        return False
                return (record['status'] == 'fixture_stop' and record['candidate_decision'] == trial['decision']
                        and type(row['evidence'].get('absolute_error')) in (int, float)
                        and row['evidence'].get('absolute_error') == trial['gradient']['absolute_error'])
            ref_oracle = host.r_exact(reference, ws, us)
            grad = host.grad(reference, ws, us, ref_oracle, weights)
            upd, rs = optimizer.update(grad, rs, reference); reference = optax.apply_updates(reference, upd)
            candidate, cs = trial['next_pair']['params'], trial['next_pair']['optimizer_state']
            diff = np.concatenate([(np.asarray(candidate[k])-np.asarray(reference[k])).ravel() for k in sorted(reference)])
            ref = np.concatenate([np.asarray(reference[k]).ravel() for k in sorted(reference)])
            distance = float(np.linalg.norm(diff)); limit = max(.001, .01*float(np.linalg.norm(ref)))
            verdict = 'trajectory_fail' if distance > limit else 'candidate_step_pass'
            numeric = ('trajectory_distance', 'trajectory_limit', 'candidate_update_error', 'exact_update_norm', 'candidate_limit', 'max_coordinate_ratio')
            if any(type(row.get(k)) not in (int, float) for k in numeric):
                return False
            if (row['decision'] != verdict or row['did_update'] is not True or row['candidate_after'] != state_digest(candidate, cs)
                    or row['reference_after'] != state_digest(reference, rs) or row['trajectory_distance'] != distance
                    or row['trajectory_limit'] != limit or row['candidate_update_error'] != trial['update_error']
                    or row['exact_update_norm'] != trial['exact_update_norm'] or row['candidate_limit'] != trial['candidate_limit']
                    or row['max_coordinate_ratio'] != trial['max_coordinate_ratio']
                    or json.dumps(row['gradient'], sort_keys=True, allow_nan=False) != json.dumps(trial['gradient'], sort_keys=True, allow_nan=False)):
                return False
            if verdict == 'trajectory_fail':
                return step == len(record['rows'])-1 and record['status'] == 'fixture_stop' and record['candidate_decision'] == verdict
        return record['status'] == 'fixture_complete' and len(record['rows']) == expected_steps
    except (KeyError, IndexError, ValueError, TypeError, OverflowError, AttributeError):
        return False
