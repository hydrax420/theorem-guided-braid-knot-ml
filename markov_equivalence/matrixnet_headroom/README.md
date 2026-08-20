# MatrixNet S10 headroom audit

This directory tests the concrete experiment committed in
[`lucas-laird/MatrixNet`](https://github.com/lucas-laird/MatrixNet) at commit
`c6456c2`: predict the order of an S10 permutation from a length-16 word in the
identity and nine adjacent transpositions.

## What the architecture actually guarantees

Matrix exponential makes every learned letter matrix invertible, and the word
is represented by their ordered product. The upstream model does **not**
enforce the S10 presentation exactly. Its committed checkpoint has raw maximum
Frobenius residuals 0.953 (identity symbol), 2.914 (involution), 1.949
(adjacent Coxeter relation), and 0.444 (far commutation).

## Results

| Protocol | Evaluation unit | MatrixNet | Strong control | Exact oracle | Verdict |
|---|---:|---:|---:|---:|---|
| Committed checkpoint, unseen-element subset | 4,616 elements | 42.01% | 25.65% lexical ExtraTrees | 100% | Positive retrospective diagnostic |
| New 70/15/15 group-disjoint split, seeds 42/43/44 | 7,249 test elements | 27.96% mean | 27.16% word MLP | 100% | **No positive replication** |

The retrospective gain is 16.36 points (paired element-bootstrap 95% CI
14.56--18.15), but the upstream notebook evaluated its nominal test loader
after every epoch and 90.01% of its test rows represent group elements already
present in training.

The prospective split has zero permutation overlap. Validation selected the
word MLP over the lexical ExtraTrees control. MatrixNet gains only 0.80 points
(95% CI 0.47--1.14); per-seed gains are -0.03, +0.80, and +1.64 points. This
misses the predeclared +2-point gate and the every-seed gate. It captures only
1.10% of the control-to-oracle gap despite 72.84 points of available predictive
headroom.

This is classification headroom, not practical algorithmic headroom. Exact
permutation multiplication and cycle decomposition solve this finite task
cheaply and perfectly.

## Reproduction

From the repository root:

```bash
PYTHONPATH=. /usr/local/bin/python3 -m \
  markov_equivalence.matrixnet_headroom.audit

PYTHONPATH=. /usr/local/bin/python3 -m \
  markov_equivalence.matrixnet_headroom.replication
```

Both commands refuse to overwrite an existing result artifact. The committed
reports are:

- `markov_equivalence/runs/matrixnet_s10_headroom.json`
- `markov_equivalence/runs/matrixnet_s10_group_disjoint_replication.json`
