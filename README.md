# Theorem-Guided Braid and Knot Machine Learning

Code and compact result artifacts for two companion studies:

1. *Theorem-Guided Machine Learning in Braid and Knot Computation*
2. *Accuracy Without Invariance: What Learned Models Actually Compute When
   They Predict Khovanov Homology*

The LaTeX manuscripts are intentionally not part of this repository. Start
with [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md) for a section-by-section map
from each paper to its entry points, tests, predeclarations, and reports.

## Repository layout

| Path | Contents |
|---|---|
| [`markov_equivalence/topology_unknot_v3/`](markov_equivalence/topology_unknot_v3/) | Exact representation, Yang--Baxter, Jones, headroom, and blind-test studies from the theorem-guided paper |
| [`markov_equivalence/unknot/`](markov_equivalence/unknot/) | Only the verified path-search and supporting primitives used by the certificate-search experiment |
| [`markov_equivalence/matrixnet_headroom/`](markov_equivalence/matrixnet_headroom/) | Retrospective and group-disjoint S10 headroom audits |
| [`khovanov/`](khovanov/) | Ground-truth oracles, corpus construction, models, orbit tests, and classical hybrid from the Khovanov paper |
| [`tests/`](tests/) | Focused mathematical and experiment-contract tests for both papers |
| [`results/`](results/) | Compact JSON reports used in the manuscripts; no checkpoints or generated label corpora |

The `markov_equivalence` namespace is retained from the research code so the
archived scripts match the code that produced the reports. Older comparator,
transverse-invariant, and unrelated unknot-detector projects are excluded.

## Installation

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Some Khovanov ground-truth checks additionally require
[`khoca`](https://github.com/soehms/khoca) and
[`Spherogram`](https://github.com/3-manifolds/Spherogram). The pure-Python
reference oracle and most unit tests do not require them. See
[`khovanov/README.md`](khovanov/README.md) for the platform-specific khoca
setup used in the study.

## Quick validation

```bash
pytest -q
```

Representative smoke runs:

```bash
python -m markov_equivalence.topology_unknot_v3.fidelity_ladder \
  --profile smoke --output /tmp/fidelity-ladder-smoke.json

python -m markov_equivalence.unknot.value_certificate_search \
  --profile smoke --output /tmp/certificate-search-smoke.json

python -m markov_equivalence.topology_unknot_v3.search_hietarinta \
  --profile smoke --output /tmp/hietarinta-smoke.json

python -m khovanov.audit_phase0 --samples 10
```

Commands refuse to overwrite existing reports unless their explicit
`--overwrite` option is supplied.

## Data and checkpoint policy

Generated Khovanov labels, training corpora, model checkpoints, and the
upstream MatrixNet checkpoint are not committed. They are either regenerable,
too large for a source archive, or subject to their original distribution
terms. Corpus builders and training/evaluation code are included, and all
paper-facing compact reports are under `results/`.

The one-shot confirmation experiment has already been consumed. Its frozen
plan, immutable consumption record, implementation, and final report are
archived; its hidden-family evaluation must not be rerun as if it were fresh.

## Provenance

See [PROVENANCE.md](PROVENANCE.md) for source commits, exclusions, and the two
small analyses reconstructed during archival review.
