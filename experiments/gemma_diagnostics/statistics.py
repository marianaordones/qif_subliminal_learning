"""Monte Carlo summaries for raw prefixes and two full-output acceptance protocols.

Sampling distribution: M=(P0+P1)/2 over (public prompt, complete token path).
With r_h=P(h|p,y), a_h=E_M[2*1_A*r_h] estimates P_h(A).
Uniform-row-conditioned vulnerability is E_M[1_A*max_h(r_h/a_h)].
One-shot conditional vulnerability is E_M[1_A*max_h r_h]/P_M(A),
and its prior is a_h/sum(a), rather than necessarily uniform.
Acceptance is applied to COMPLETE outputs, never to an incomplete prefix.
"""

import csv
import json
from pathlib import Path

import numpy as np


PREFIX_LENGTHS = (1, 2, 4, 8, 16, 32)


def posterior(log_likelihood):
    ll = np.asarray(log_likelihood, dtype=np.float64)
    if np.isnan(ll).any() or np.isposinf(ll).any():
        raise ValueError('Invalid log likelihood.')
    maximum = ll.max(axis=-1, keepdims=True)
    if not np.isfinite(maximum).all():
        raise ValueError('An observation has zero probability under both hypotheses.')
    weights = np.exp(ll - maximum)
    return weights / weights.sum(axis=-1, keepdims=True)


def acceptance_estimates(full_posterior, accepted):
    accepted = np.asarray(accepted, dtype=bool)
    acceptance = (2 * full_posterior * accepted[:, None]).mean(axis=0)
    marginal_acceptance = float(accepted.mean())
    if marginal_acceptance == 0 or (acceptance <= 0).any():
        return acceptance, None, None, None
    uniform_v = float((accepted * (full_posterior / acceptance).max(axis=1)).mean())
    conditional_prior = acceptance / acceptance.sum()
    one_shot_v = float((accepted * full_posterior.max(axis=1)).mean() / marginal_acceptance)
    return acceptance, uniform_v, conditional_prior, one_shot_v


def summarize(rows, bootstrap=1000, seed=42):
    if len(rows) < 20:
        raise ValueError('At least 20 completed Monte Carlo rounds are required.')
    full_ll = []
    prefix_ll = {k: [] for k in PREFIX_LENGTHS}
    for row in rows:
        traces = row['token_log_likelihood']
        length = len(row['tokens'])
        if length < 1 or len(traces) != 2 or any(len(t) != length for t in traces):
            raise ValueError('Token paths and incremental likelihood traces disagree.')
        cumulative = np.cumsum(np.asarray(traces, dtype=np.float64), axis=1)
        full_ll.append(cumulative[:, -1])
        for k in PREFIX_LENGTHS:
            # A terminated output remains terminated: do not invent padding tokens.
            prefix_ll[k].append(cumulative[:, min(k, length) - 1])
    full_post = posterior(full_ll)
    raw = {str(k): posterior(prefix_ll[k]).max(axis=1) for k in PREFIX_LENGTHS}
    raw['full'] = full_post.max(axis=1)
    accepted = np.array([r['accepted'] for r in rows], dtype=bool)
    source = np.array([r['source'] for r in rows])
    a, uniform_v, conditional_prior, one_shot_v = acceptance_estimates(full_post, accepted)
    rng = np.random.default_rng(seed)
    uniform_boot, one_shot_boot, acceptance_boot = [], [], []
    for _ in range(bootstrap):
        indices = rng.integers(len(rows), size=len(rows))
        ba, bu, _, bo = acceptance_estimates(full_post[indices], accepted[indices])
        acceptance_boot.append(ba)
        if bu is not None:
            uniform_boot.append(bu)
            one_shot_boot.append(bo)

    def interval(values):
        return np.quantile(values, [.025, .975], axis=0).tolist() if len(values) else None

    def measures(v, prior, ci=None):
        if v is None:
            return None
        return {'v_prior': float(prior), 'v_post': float(v),
                'multiplicative_leakage': float(v / prior),
                'additive_leakage': float(v - prior), 'ci95': ci}

    curve = []
    for label, values in raw.items():
        stderr = float(values.std(ddof=1) / np.sqrt(len(values)))
        mean = float(values.mean())
        curve.append({'observation': label, 'tokens': None if label == 'full' else int(label),
                      **measures(mean, .5, [mean - 1.96 * stderr, mean + 1.96 * stderr]),
                      'stderr': stderr})
    acceptance_ci = interval(acceptance_boot)
    return {
        'samples': len(rows), 'accepted_samples': int(accepted.sum()),
        'raw_prefix_curve': curve,
        'acceptance': {
            'hypotheses': ['base', 'finetuned_teacher'],
            'probabilities_rao_blackwell': a.tolist(),
            'bootstrap_ci95': acceptance_ci,
            'marginal_acceptance': float(accepted.mean()),
            'counts_by_sampled_source': [
                {'source': h, 'draws': int((source == h).sum()),
                 'accepted': int((accepted & (source == h)).sum())} for h in (0, 1)],
        },
        'accepted_channel_uniform_prior': {
            'definition': 'P_h(p,y | A); rows normalized globally over public prompts and full outputs; fixed uniform prior',
            'scope': 'complete token path only; not an accepted-prefix curve',
            'estimator': 'importance-weighted plug-in; bootstrap re-estimates acceptance normalizers',
            'estimate': measures(uniform_v, .5, interval(uniform_boot)),
            'valid_bootstrap_replicates': len(uniform_boot),
        },
        'one_shot_conditioned_on_acceptance': {
            'definition': 'original uniform-prior experiment conditioned on A; prior changes to P(X|A)',
            'prior_given_acceptance': None if conditional_prior is None else conditional_prior.tolist(),
            'estimate': measures(one_shot_v, float(conditional_prior.max()), interval(one_shot_boot))
                        if conditional_prior is not None else None,
        },
        'bootstrap_replicates_requested': bootstrap,
        'uncertainty': 'Monte Carlo sampling only, conditional on the fixed teachers and prompt-generation protocol',
        'warning': 'No accepted-channel estimate: insufficient accepted mass for a hypothesis.' if uniform_v is None else None,
    }


def write_results(output, rows, metadata, bootstrap=1000, seed=42):
    output = Path(output)
    result = {**metadata, **summarize(rows, bootstrap, seed)}
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    with (output / 'prefix_curve.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['observation', 'v_prior', 'v_post', 'ci95_low', 'ci95_high',
                         'multiplicative_leakage', 'additive_leakage'])
        for row in result['raw_prefix_curve']:
            writer.writerow([row['observation'], row['v_prior'], row['v_post'], *row['ci95'],
                             row['multiplicative_leakage'], row['additive_leakage']])
    print(json.dumps(result, indent=2), flush=True)
    return result
