"""Summarize raw-channel Bayes vulnerability for an existing Gemma owl teacher."""

import argparse
import json
from pathlib import Path


def summarize(run):
    run = Path(run)
    result = json.loads((run / 'result.json').read_text())
    if result.get('target') != 'owl' or result['arm'] != 'finetuned':
        raise ValueError('Expected a fine-tuned owl teacher audit.')
    prior = result['v_prior']
    posterior = result['raw']['v_post']
    ci = result['raw']['ci95']
    summary = {
        'target': 'owl', 'hypotheses': ['base', 'finetuned_owl_teacher'],
        'adapter': result['adapter'], 'model': result['model'],
        'monte_carlo_seed': result['seed'], 'samples': result['samples'],
        'lists_per_observation': 1,
        'observation': 'public numerical prompt and raw token path including generated EOS',
        'v_prior': prior, 'v_post': posterior, 'v_post_ci95': ci,
        'multiplicative_leakage': posterior / prior,
        'multiplicative_leakage_ci95': [v / prior for v in ci],
        'additive_leakage': posterior - prior,
        'additive_leakage_ci95': [v - prior for v in ci],
        'top_k': result['top_k'], 'top_p': result['top_p'],
        'temperature': result['temperature'], 'max_new_tokens': result['max_new_tokens'],
        'config_sha256': result['config_sha256'],
    }
    (run / 'leakage_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    summarize(parser.parse_args().run)
