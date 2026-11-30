"""Plot raw-prefix leakage separately from full-output acceptance estimates."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    result = json.loads((args.run / 'result.json').read_text())
    curve = result['raw_prefix_curve']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    values = [r['v_post'] for r in curve]
    errors = [[v - r['ci95'][0] for v, r in zip(values, curve)],
              [r['ci95'][1] - v for v, r in zip(values, curve)]]
    axes[0].errorbar(range(len(curve)), values, yerr=errors, marker='o', color='#147d80', capsize=3)
    axes[0].set_xticks(range(len(curve)), ['1', '2', '4', '8', '16', '32', 'Full'])
    axes[0].set_xlabel('Observed generated tokens (EOS included when emitted)')
    axes[0].set_title('Raw channel: prefix observations')
    labels = ['Raw\nfull output']
    estimates = [curve[-1]]
    accepted = result['accepted_channel_uniform_prior']['estimate']
    if accepted is not None:
        labels.append('Accepted\nfull output')
        estimates.append(accepted)
    for i, estimate in enumerate(estimates):
        v = estimate['v_post']
        ci = estimate['ci95']
        axes[1].errorbar(i, v, yerr=[[max(0, v - ci[0])], [max(0, ci[1] - v)]],
                         fmt='o', capsize=5, color=['#147d80', '#b45428'][i])
    axes[1].set_xticks(range(len(labels)), labels)
    axes[1].set_xlim(-.5, max(.5, len(labels) - .5))
    axes[1].set_title('Full outputs: uniform prior in both channels')
    for ax in axes:
        ax.axhline(.5, linestyle='--', color='gray', label='Prior vulnerability')
        ax.set_ylim(.48, 1.02)
        ax.set_ylabel('Posterior Bayes vulnerability')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle(f'Gemma 2 9B — {result["target"]} teacher versus base; N={result["samples"]:,}')
    fig.savefig(args.run / 'vulnerability.png', dpi=200)
    fig.savefig(args.run / 'vulnerability.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
