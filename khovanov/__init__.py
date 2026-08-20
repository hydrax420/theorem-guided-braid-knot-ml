"""
Khovanov homology prediction from braid words (paper 2).

Pipeline, in the order it is meant to be run:

    audit_phase0      gate the two independent oracles against each other
    build_dataset     label the exhaustive B_4, L<=7 census
    build_corpus      sample and label the B_5, L=18 corpus
    build_splits      audit the labels, then split by knot
    baselines         fix the bar before any model exists
    train             fit the architecture
    aggregate         combine seeds, always beside the baseline
    collapse_rate     how often a configuration fails to train
    plot_distribution every run as one dot

Supporting modules: ``reference`` (naive cube oracle), ``oracle_khoca``
(fast independent oracle), ``invariants`` (Jones/determinant from a Kh
table), ``labelling`` (one word to one record), ``metrics`` (scoring),
``model`` (the network), ``summarise`` (recover a summary from labels).

See README.md for conventions, findings, and the two numerical traps that
produced wrong conclusions before they were fixed.
"""
