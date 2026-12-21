"""One synthetic in-memory guarded update; not the G4 training driver."""
import copy
from scripts.g4_update_probe_terra import update_precheck


def guarded_step(params, optimizer_state, optimizer, candidate_gradient, exact_gradient):
    """Evaluate both hypothetical branches and return candidate only on pass.

    A caller must durably commit the pair atomically and verify provenance. This
    helper cannot validate the optimizer, data, RNG, or any real trajectory.
    """
    result = update_precheck(params, optimizer_state, optimizer, candidate_gradient, exact_gradient)
    gradient = result.get('gradient')
    if result['decision'] != 'candidate_update_pass':
        evidence = {k: result[k] for k in ('update_error', 'exact_update_norm', 'candidate_limit', 'max_coordinate_ratio') if k in result}
        return {'decision': result['decision'], 'next_pair': None, 'gradient': gradient, **evidence}
    hypothetical = result['hypothetical_update']
    return {'decision': 'candidate_update_pass', 'next_pair': {
        'params': copy.deepcopy(hypothetical['candidate_params']),
        'optimizer_state': copy.deepcopy(hypothetical['candidate_state'])},
        'update_error': result['update_error'], 'exact_update_norm': result['exact_update_norm'], 'candidate_limit': result['candidate_limit'],
        'max_coordinate_ratio': result['max_coordinate_ratio'], 'gradient': gradient}
