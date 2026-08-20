#!/usr/bin/env python3
"""
khovanov/plot_distribution.py -- every run's support F1, one dot each.

The question this answers is whether "collapse" is a discrete failure mode or
the tail of a continuum. A histogram would hide that behind bin edges at these
sample sizes, and a box plot would hide it entirely, so every run is drawn as
its own dot: the gap between clusters (or absence of one) is then read
directly off the page rather than inferred from a summary statistic.

Usage::

    python3 -m khovanov.plot_distribution
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1 and 2 of the reference palette, validated:
# worst adjacent CVD dE 24.7 (protan), normal-vision dE 33.6, contrast >= 3:1.
SERIES = {'d=8': '#2a78d6', 'd=32': '#eb6834'}
INK = '#0b0b0b'
MUTED = '#52514e'
GRID = '#e3e2df'
SURFACE = '#fcfcfb'

BASELINE = 0.3943      # best lexical baseline (nearest neighbour)
FUSION = 0.5218        # gated fusion, 3 seeds


def load(stem, tag):
    values = {}
    for path in sorted(glob.glob(f'{stem}_phase3_{tag}_seed*.json')):
        match = re.search(r'_seed(\d+)\.json$', os.path.basename(path))
        if not match:
            continue
        try:
            values[int(match.group(1))] = json.load(
                open(path))['test']['support_f1']
        except (KeyError, json.JSONDecodeError):
            continue
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stem', default='runs/khovanov_b5_L18')
    parser.add_argument('--out', default='runs/khovanov_collapse_distribution.png')
    args = parser.parse_args()

    arms = [('d=8', load(args.stem, 'orth_d8')),
            ('d=32', load(args.stem, 'sqrt_d32'))]

    fig, ax = plt.subplots(figsize=(10, 4.0))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # Reference lines first, so data marks sit above them.
    for x, label, style in ((BASELINE, 'lexical baseline', ':'),
                            (FUSION, 'gated fusion', '--')):
        ax.axvline(x, color=MUTED, linewidth=1, linestyle=style, zorder=1)
        ax.text(x, 1.62, f' {label}\n {x:.3f}', color=MUTED, fontsize=8,
                va='top', ha='left' if x == BASELINE else 'right',
                linespacing=1.4)

    for row, (name, values) in enumerate(arms):
        if not values:
            continue
        colour = SERIES[name]
        seeds = sorted(values)
        # Deterministic vertical spread so overlapping runs stay countable;
        # no randomness, so the figure is reproducible.
        for k, seed in enumerate(seeds):
            offset = ((k % 7) - 3) * 0.028
            ax.plot(values[seed], row + offset, 'o', color=colour,
                    markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.2, zorder=3, alpha=0.95)
        ax.text(0.352, row, name, color=INK, fontsize=12, va='center',
                ha='right', fontweight='bold')
        ax.text(0.352, row - 0.17, f'n={len(values)}', color=MUTED,
                fontsize=9, va='center', ha='right')

    ax.set_xlim(0.35, 0.62)
    ax.set_ylim(-0.55, 1.75)
    ax.set_yticks([])
    ax.set_xlabel('support F1 on held-out knots', color=MUTED, fontsize=10)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis='x', color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(GRID)

    ax.set_title('Every training run, one dot each — trace expert by width',
                 color=INK, fontsize=13, loc='left', pad=26)

    fig.tight_layout()
    fig.savefig(args.out, dpi=170, facecolor=SURFACE)
    print(f'wrote {args.out}')
    for name, values in arms:
        if values:
            low = [v for v in values.values() if v < 0.5]
            print(f'  {name}: n={len(values)}  below 0.5: {len(low)} '
                  f'{sorted(round(v, 3) for v in low)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
