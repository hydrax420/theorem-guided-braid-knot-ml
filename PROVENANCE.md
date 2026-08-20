# Provenance and curation boundary

This repository was assembled as a paper-facing archive on 20 August 2026.

## Source snapshots

- Theorem-guided experiments: `hydrax420/PTIw-MatrixNet`, commit
  `4ee8fb6045f8fd59fd8040bab47175df875476fd` plus the already committed
  paper-facing experiment files in its history.
- Khovanov experiments: commit
  `d7d8ffbd031d623510bb225e3eddd33298d02468` from the dedicated Khovanov
  worktree.
- MatrixNet S10 retrospective audit: upstream `lucas-laird/MatrixNet` commit
  `c6456c2`, as recorded in the archived audit report.

## Included

- Every Python entry point used to build, train, audit, or evaluate an
  experiment reported in either paper.
- Focused mathematical and experiment-contract tests.
- Frozen predeclarations and the consumed blind-test record.
- Compact JSON result reports, including individual Khovanov seed reports.
- The small amount of older unknot code actually imported by the verified
  certificate-search and residual-evaluation paths, plus three compact frozen
  supporting reports needed to replay those experiment-contract tests.

## Excluded

- LaTeX sources and compiled papers.
- Generated Khovanov label corpora and split row lists.
- Model checkpoints, caches, Python bytecode, and OS metadata.
- Earlier Plamenevskaya/transverse-invariant experiments, the same-knot
  comparator, unrelated diagnostic packages, and the frozen unknot-detector
  release as a standalone project.
- Large intermediate Jones training corpora. Their builders, hashes, and
  compact evaluation reports remain present.

Archived JSON reports retain their original provenance fields, including some
machine-local absolute paths. These strings are historical metadata, not
current runtime defaults; portable source defaults use repository-relative
paths or explicit CLI arguments.

## Reconstructed analysis drivers

The original project retained the final JSON but not the ad-hoc driver for two
small analyses:

- `pivot_order_headroom.py`
- `hietarinta_basin_predictability.py`

They were reconstructed during archival review from the preserved protocol,
configuration, underlying exact code, and final reports. The pivot driver
performs the complete exact determinant experiment. The basin driver rebuilds
all 1,024 initializations from the recorded PyTorch seed and consumes the
archived optimization/classification endpoints. The original compact JSON
files remain the authoritative numerical records cited by the paper.
