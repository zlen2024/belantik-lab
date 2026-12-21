"""Terra's pure, fail-closed fixture for trajectory record integrity.

This validates caller-supplied records, not a real trainer or their scientific
truth. No optimizer is run; no data or model files are read.
"""
import math
import re


_SHA = re.compile(r'^[0-9a-f]{64}$')
_DECISIONS = {'candidate_step_pass', 'gradient_fail', 'update_fail', 'trajectory_fail', 'invalid'}


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def validate_trajectory_records(records, *, seed, code_sha, data_sha, max_steps=8, posterior_count=48):
    """Check exact step prefix, hash and pre-update stop semantics.

    All expected controls/hashes must come from a trusted preregistered manifest,
    not from the records being validated. A legitimate stopped prefix remains a
    recorded failure; an incomplete pass is invalid.
    """
    if (not _integer(seed) or not _integer(max_steps) or max_steps <= 0
            or not _integer(posterior_count) or posterior_count <= 0
            or not isinstance(code_sha, str) or not _SHA.fullmatch(code_sha)
            or not isinstance(data_sha, str) or not _SHA.fullmatch(data_sha)):
        raise ValueError('invalid trusted manifest')
    if not isinstance(records, list) or not 1 <= len(records) <= max_steps:
        return 'invalid'
    for expected_step, row in enumerate(records):
        if not isinstance(row, dict):
            return 'invalid'
        if (not _integer(row.get('seed')) or row['seed'] != seed
                or not _integer(row.get('step')) or row['step'] != expected_step
                or row.get('code_sha256') != code_sha or row.get('data_sha256') != data_sha
                or not isinstance(row.get('decision'), str)
                or row['decision'] not in _DECISIONS or type(row.get('did_update')) is not bool):
            return 'invalid'
        decision = row['decision']
        if decision == 'invalid':
            return 'invalid'
        ids = row.get('posterior_ids')
        if (not isinstance(ids, list) or len(ids) != posterior_count
                or any(not _integer(i) for i in ids) or set(ids) != set(range(posterior_count))):
            return 'invalid'
        measurement = row.get('absolute_error')
        if isinstance(measurement, bool) or not isinstance(measurement, (int, float)):
            return 'invalid'
        try:
            if not math.isfinite(measurement) or measurement < 0:
                return 'invalid'
        except (OverflowError, TypeError, ValueError):
            return 'invalid'
        if decision == 'update_fail':
            try:
                values = [row.get(k) for k in ('update_error', 'exact_update_norm', 'candidate_limit', 'max_coordinate_ratio')]
                if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in values):
                    return 'invalid'
                error, exact_norm, limit, ratio = values
                if not math.isclose(limit, .05 * max(exact_norm, .001), rel_tol=1e-12, abs_tol=0):
                    return 'invalid'
                computed_limit = .05 * max(exact_norm, .001)
                if error + 1e-14 * max(error, 1.) < ratio * .00005:
                    return 'invalid'
                if error <= computed_limit and ratio <= 1:
                    return 'invalid'
                before, after = row.get('state_before_sha256'), row.get('state_after_sha256')
                if not isinstance(before, str) or not _SHA.fullmatch(before) or before != after:
                    return 'invalid'
            except (OverflowError, TypeError, ValueError):
                return 'invalid'
        if decision == 'candidate_step_pass':
            if not row['did_update']:
                return 'invalid'
        else:
            # Gradient or update failure stops before update; trajectory failure is
            # observed after the completed update and stops future updates.
            expected_update = decision == 'trajectory_fail'
            if row['did_update'] != expected_update or expected_step != len(records) - 1:
                return 'invalid'
            return decision
    return 'fixture_complete' if len(records) == max_steps else 'invalid'
