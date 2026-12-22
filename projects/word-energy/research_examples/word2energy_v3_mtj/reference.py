"""Generate exact and seeded Monte Carlo references for a unary Ising example."""
import csv
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def log_z(fields):
    return sum(math.log(2.0 * math.cosh(h)) for h in fields)

def log_overlap(left, right):
    midpoint = [(a + b) / 2.0 for a, b in zip(left, right)]
    return log_z(midpoint) - (log_z(left) + log_z(right)) / 2.0

def main():
    data = json.loads((ROOT / 'instance.json').read_text(encoding='utf-8'))
    fields = data['fields']
    assert all(len(v) == 900 for v in fields.values())
    rng = random.Random(29043)
    samples = 10000
    results = {'seed': 29043, 'samples_per_setting': samples,
               'convention': 'E(s) = -sum(h_i*s_i), beta=1, s_i in {-1,+1}, J=0',
               'words': {}, 'pair': {}, 'blocks': []}
    with (ROOT / 'marginals.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['word', 'index', 'field', 'exact_p_plus', 'mc_p_plus', 'mc_count_plus', 'mc_standard_error'])
        for word, h in fields.items():
            errors = []
            for i, value in enumerate(h):
                prob = (1.0 + math.tanh(value)) / 2.0
                count = sum(rng.random() < prob for _ in range(samples))
                observed = count / samples
                se = math.sqrt(prob * (1 - prob) / samples)
                errors.append(observed - prob)
                writer.writerow([word, i, format(value, '.12g'), format(prob, '.12g'),
                                 format(observed, '.12g'), count, format(se, '.12g')])
            results['words'][word] = {'log_partition': log_z(h),
                                      'mean_p_plus': sum((1 + math.tanh(x)) / 2 for x in h) / len(h),
                                      'mc_marginal_rmse': math.sqrt(sum(x*x for x in errors) / len(errors)),
                                      'mc_max_absolute_error': max(abs(x) for x in errors)}
    left, right = fields['music'], fields['musical']
    full_score = log_overlap(left, right)
    for block in data['blocks']:
        start, stop = block['start_inclusive'], block['stop_exclusive']
        a, b = left[start:stop], right[start:stop]
        results['blocks'].append({'index': block['index'], 'n_spins': len(a),
                                  'start_inclusive': start, 'stop_exclusive': stop,
                                  'exact_log_overlap': log_overlap(a, b)})
    block_sum = sum(row['exact_log_overlap'] for row in results['blocks'])
    results['pair'] = {'left': 'music', 'right': 'musical', 'exact_log_overlap': full_score,
                       'bhattacharyya_coefficient': math.exp(full_score),
                       'sum_block_log_overlaps': block_sum,
                       'absolute_block_sum_error': abs(block_sum - full_score)}
    (ROOT / 'reference_results.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(results, indent=2))

if __name__ == '__main__':
    main()
