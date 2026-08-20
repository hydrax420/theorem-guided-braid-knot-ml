# Topology-informed unknot detector v3

This package is an isolated research extension. It does not modify the frozen
`unknot_detector_v1` release or the verifier-bounded `topology_unknot` v2
implementation.

## Decision order

The original v3 cascade follows one strict order:

1. exact one-sided Alexander, Fox-coloring, Bennequin, and finite-group gates;
2. exact normalized Jones polynomial;
3. a simplification path that is independently replayed and verified;
4. only then, an explicitly non-certificate learned probability.

A non-unit Alexander or Jones polynomial certifies a non-unknot. Equality with
the unknot polynomial is only an abstention. The learned model never turns an
equality or a probability into a mathematical proof.

The separately gated pre-Jones experiment measures what the model learns past
the cheaper invariants. `prejones_predict.py` instead runs:

1. exact Alexander, Fox-coloring, Bennequin, and finite-group gates;
2. an independently replayed and verified simplification path search;
3. an explicitly non-certificate topology-free neural estimate;
4. exact Jones as the final safety/certificate gate.

The neural estimate cannot override either exact certificate stage. A
Jones-fed model is retained only as a non-deployment upper-bound ablation.

Run inference without any neural fallback:

```bash
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.predict '[1]' \
  --no_release_residual
```

## Implemented architecture changes

`model.py` removes the learned log-determinant/writhe channel. Each signed
generator is the exponential of a traceless learned logarithm, so determinant
one and inverse pairing are architectural properties. Products are
renormalized after every letter. The `preserve` mode reconstructs the original
signed-log traces from the accumulated scale without overflow; the `blind`
ablation intentionally discards the scale. Matrix dimensions 6, 8, and 12 are
supported, with 8 as the v3 default.

`auxiliary.py` and `pretrain_alexander.py` provide exact cached Alexander
coefficient targets, a masked regression head, a train/validation-disjoint
learning curve, cosine scheduling, and a validation gate. The symbolic SymPy
labeler is not fast enough to justify a ten-million-example launch, so scaling
is intentionally gated behind a smaller measured learning curve.

`r_matrix.py` implements an analytic enhanced Hecke/Yang--Baxter solution and
checks YBE, inverse, Hecke, enhancement, both partial traces, and far
commutation. `jones.py` independently implements the sparse
Temperley--Lieb/Kauffman bracket calculation. The two evaluators agree in the
tests. This makes the Jones branch exact; unconstrained gradient updates are
not allowed to move it off the Yang--Baxter variety.

`features.py` can cache exact Alexander and multi-point Jones values for
controlled neural ablations. `train_residual.py` adds:

- whole-pair length curricula without truncating braid words;
- retained hard-negative mining and oversampling;
- cosine learning-rate scheduling and EMA validation weights;
- d=6/8/12, scale-preserving/scale-blind, and Jones-fusion ablations in a
  declared order;
- a shortcut audit on the claimed post-certificate residual;
- a hard rule that the test split is not evaluated unless every validation
  gate passes and `--open_test` is explicit.

`prejones_data.py` constructs the missing two-class residual from the locked
same-grid corpus. It splits the 83 source pairs before augmentation and uses
out-of-fold spelling-propensity matching to select disjoint Markov views. Its
shortcut gate uses `max(AUC, 1-AUC)`, preventing a perfectly invertible
below-chance baseline from passing. `train_prejones.py` trains only the
topology-free d=8 branch as the deployment candidate and separately reports a
Jones-feature upper bound.

`jones_distill.py` is a training-only teacher. It generates 10,000 random knot
closures through length 60, splits base words before their Markov views,
verifies every view against the exact Jones polynomial, and regresses four
signed-log polynomial evaluations. Only a validation-gated encoder transfers;
the auxiliary head is discarded and Jones is never an inference input.

`prejones_family_data.py` expands the difficult residual to 198 sanctioned,
exactly rechecked Alexander-unit/Jones-nonunit presentations from 22 knot
families. It splits whole families and certified positive sources before view
generation, selects four length-60 views using linear and nonlinear nuisance
propensities, and keeps three confirmation families unmaterialized.
`train_prejones_family.py` trains source-orbit bags, mines the lowest source
margins, and selects checkpoints on independent-source validation AUC. A short
frozen-encoder phase and a lower encoder learning rate protect distilled
topology from catastrophic forgetting. `aggregate_prejones_family.py` combines
three gated runs after subtracting each validation-threshold logit.

## Measured results

### Pre-Jones residual

The newer family-held-out development artifact has 138 training and 30
validation negative sources across 16 and 3 disjoint knot families. The
positive side uses 23 training controls and 30 unique validation controls;
another 30 negative/positive sources across 3 families remain unmaterialized
for confirmation. Four views per label yield 1,104/240 rows through length 60.
All 198 negative sources survive the Alexander/Fox/Bennequin/S3/A4 cascade.
There is zero family, source, control, or generated-word overlap.

The orientation-free validation shortcut AUCs are 0.5460 for logistic
spelling, 0.5385 for random forest, and 0.5241 for extra trees. Random
initialization reaches 0.5822 independent-source AUC. Jones distillation raises
the tuned seeds 42/43/44 to 0.7633/0.7844/0.7656, or 0.7711 +/- 0.0095. The
uniform centered-logit ensemble reaches 0.7811 source AUC, 0.800 paired ranking,
and 1.000 family AUC. The family metric contains only three held-out negative
families and is therefore a coarse check. These are development-validation
results; confirmation was not materialized or evaluated and no test split was
created. The older 0.8254 ensemble used an already-inspected within-family
development split, so it is not a like-for-like performance reference.

The Jones teacher itself improves held-out relative MSE from 0.9296 at 2,000
training words to 0.9070 at 8,000, with 0.9955 Markov-view embedding cosine.
Its unknot-test status is explicitly false and its head is absent from every
deployment checkpoint.

The missing Jones denominator is now explicit on exactly the same
family-held-out validation split. A train-only logistic readout of the four
exact Jones evaluations has 1.0000 independent-source AUC over 60 sources (30
per class), or 900/900 pairwise AUC credit. The 0.7811 pre-Jones ensemble is
703/900 on that denominator. It therefore captures 56.22% of the available
above-chance AUC headroom: `(0.7811 - 0.5) / (1.0 - 0.5)`. Confirmation remains
unmaterialized. The fixed-threshold Jones accuracy is 0.8833 despite perfect
AUC because the training-fitted probabilities are not validation-calibrated;
the ceiling claim is about ranking, not a selected threshold.

Fresh student--teacher fidelity was then measured on 100,000 unique random
knot braids through length 60 and braid indices B2--B9, excluding all 20,000
distillation base/view hashes with zero exact overlap. Global standardized MSE
is 1.0139, explained teacher variance is 6.59%, mean channel Pearson is 0.2535,
and sign agreement is 49.22%. Explained variance by index is 37.44% at B2,
-2.44% at B3, -0.79% at B4, and 0.28%, 0.45%, 0.94%, 1.45%, and 1.10% at
B5--B9. Combined B5--B9 fidelity is only 0.67% over 31,907 examples. Aggregate
length fidelity drops from 20.41% at lengths 5--14 to 5.50% at 53--60, but
this is partly B2 signal; within B5--B9 it drops from 20.87% to -0.10%. This is
a student capacity/representation and index-generalization bottleneck, not a
Jones-feature ceiling: the exact feature ranks the family split perfectly,
while the student has essentially not learned it in the task's B5--B9 regime.

The low fidelity is not a post-classification forgetting artifact. The formal
provenance audit matches the fidelity report's checkpoint SHA-256 to the
standalone 8,000-example Jones-distillation checkpoint, verifies that it still
contains the auxiliary Jones head, and shows that all three later family
classifiers have different encoder hashes and no Jones head. The reported
fidelity was therefore measured before discriminative fine-tuning.

A single predeclared B3-only saturation run then held the architecture,
optimizer, losses, and length envelope fixed while using 100,000 B3 training
bases and 25,000 disjoint B3 validation bases. After 20 epochs, the selected
checkpoint explains only 6.50% of Jones variance on its own training set and
5.61% on validation. A further 100,000 fresh B3 words, excluding all 250,000
corpus base/view hashes, give standardized MSE 0.9510, 6.08% explained
variance, Pearson 0.2465, and zero overlap. Explained variance by length falls
from 37.99% at 5--14 to 19.24%, 9.98%, 4.31%, 2.74%, and 1.61%. Index balancing
alone is therefore not the remedy: the present representation/optimization
system can approximate short B3 words but cannot compose Jones information
through long B3 words. This is one fixed-seed architectural diagnostic, not a
claim that a larger or structurally different network cannot learn B3 Jones.

### Exact B3 Burau fidelity harness

Before this harness was implemented or run, its success criterion was frozen:
explained Jones variance had to exceed 0.99 in every existing length bucket,
with no length-decay curve (maximum bucket spread 0.001). The harness uses the
exact two-dimensional reduced Burau matrices in complex128, per-letter
Frobenius renormalization, and the closed-B3 Jones normalization at the same
four `A` points as the learned audit. It ran on the identical fresh-word stream
as the B3 saturation result (matching ordered-stream SHA-256
`a5dfee507fc75b0db3bb20772a529fb947507fcba6b7eb43cba6fbf43dbdb931`).

| Length | Fresh words | Learned B3 explained variance | Exact Burau explained variance |
|---|---:|---:|---:|
| 05--14 | 14,714 | 0.3799 | 1.0000000000000000 |
| 15--24 | 18,557 | 0.1924 | 1.0000000000000000 |
| 25--34 | 18,588 | 0.0998 | 1.0000000000000000 |
| 35--44 | 18,412 | 0.0431 | 1.0000000000000000 |
| 45--52 | 14,897 | 0.0274 | 1.0000000000000000 |
| 53--60 | 14,832 | 0.0161 | 0.9999999999999997 |
| **Global** | **100,000** | **0.0608** | **0.9999999999999999** |

The exact harness has standardized MSE `1.0441e-16`, Pearson correlation
`1.0`, sign agreement `1.0`, and bucket spread `3.33e-16`. Its checkpoint hash
was verified after reload; 24 fresh words also agree with the independent
Temperley--Lieb/Kauffman evaluator to at most `3.40e-11` in signed-log units.
The largest braid/inverse/determinant residual is `2.63e-16`. The report is
`runs/topology_v3_burau_harness_fidelity_100k.json`.

The score uses four fixed values `t=A^-4`, because the unchanged target is four
Jones evaluations. A single learned unit-circle `q` supplies only one
evaluation and cannot reproduce that target without changing the audit. The
requested unit-circle feature and algebra checks are still included, but they
are not substituted for the scored denominator. Also,
`(sigma1 sigma2)^2` is the B3 trefoil check; `(sigma1 sigma2)^3` closes to the
three-component `T(3,3)` link, not the trefoil.

**Verdict: harness validated.** The earlier 6.5% B3 saturation result is a real
representation/optimization limitation, not a broken fidelity metric.

### Exact-representation fidelity ladder

The B3 script is now generalized into a registry-driven ladder. Each
`RungConfig` binds four components: a target invariant/representation image,
an independent exact reference, a parametrized Torch model, and either a
masked continuous-variance or discrete exact-match reporter. Variable output
sizes are masked inside the shared evaluator, so scalar, permutation-vector,
and matrix targets use the same runner and JSON schema.

| Order | Rung | Scope | Fresh words | Fidelity | Maximum discrepancy |
|---:|---|---|---:|---:|---:|
| 1 | `Z (B2)` | scalar exponent sum | 10,000 | VE 1.0000 | 0 |
| 2 | `S_n` | B2--B9 permutation vectors | 40,000 | exact match 1.0000 | Hamming 0 |
| 3 | reduced Burau | B2--B9, dimensions 1--8 | 135,000 | VE 1.0000 | `5.22e-15` |
| 4 | LKB | B9, dimension 36 | 500 | VE 1.0000 | `2.66e-15` |

The reduced-Burau reference does not reuse the model's generator code. It
starts from the unreduced matrices, changes to the cumulative quotient basis,
extracts the reduced block, and transposes into the project's convention. The
model independently uses the explicit left-boundary, interior, and
right-boundary blocks from Kassel--Turaev Theorem 3.9. Across all generators
and B2--B9, their maximum pre-word discrepancy is zero; the maximum braid
relation residual is also zero and the maximum inverse residual is
`1.18e-16`.

| B9 word length | Fresh words | Burau explained variance | Maximum error |
|---|---:|---:|---:|
| 05--14 | 17,895 | 1.0000 | `1.33e-15` |
| 15--24 | 17,823 | 1.0000 | `1.78e-15` |
| 25--34 | 17,603 | 1.0000 | `2.00e-15` |
| 35--44 | 17,903 | 1.0000 | `2.22e-15` |
| 45--52 | 14,387 | 1.0000 | `2.66e-15` |
| 53--60 | 14,389 | 1.0000 | `3.11e-15` |

Thus exact reduced-Burau parametrization scales to B9 with no length decay.
This isolates the old soft arbitrary-matrix construction as a real problem,
but it does not prove that its Jones ceiling was *entirely* caused by
underparametrization and soft constraints: reduced Burau is not faithful for
`n >= 5` and, unlike the special B3 identity, its B9 matrix does not determine
the full Jones target.

Rung 4 uses the corrected seven-case `x_ij` action in Krammer's published
Section 3. Its B9 matrices have dimension `9*8/2 = 36`; the maximum relation
residual is `4.16e-17` and inverse residual is `1.64e-16`. The finite run
validates the implementation and harness. The statement that symbolic LKB is
faithful for all braid indices is the Bigelow--Krammer theorem, not an
empirical conclusion from 500 specialized matrices. Sources:
[Kassel--Turaev](https://web.math.ucsb.edu/~bigelow/books/kasselturaev.pdf),
[Krammer](https://arxiv.org/pdf/math/0405198), and
[Bigelow](https://arxiv.org/pdf/math/0005038).

**Verdict: all four configured rungs validated; the 100,000-word B9 Burau gate
passed at machine precision.** The schema-stable report is
`runs/topology_v3_exact_representation_ladder.json`.

### LKB scaled audit

The fourth rung now uses 100,000 fresh words, stratified over B4--B9 and
lengths 5--60. Per-letter Frobenius renormalization and a separate accumulated
log scale are enabled before evaluation. The NumPy reference is independent of
the Torch model: it evaluates the corrected standard-fork action from
Bigelow's Theorem 4.1, then changes coordinates into Krammer's basis; the model
retains Krammer's direct seven-case action. Bigelow's author errata flags a
sign error in the printed theorem, and the corrected sign is independently
checked by the braid relations.

| Word length | Fresh words | LKB explained variance | Maximum error |
|---|---:|---:|---:|
| 05--14 | 17,768 | 1.0000 | `6.02e-15` |
| 15--24 | 17,631 | 1.0000 | `8.48e-15` |
| 25--34 | 17,905 | 1.0000 | `9.74e-15` |
| 35--44 | 17,971 | 1.0000 | `2.50e-14` |
| 45--52 | 14,361 | 1.0000 | `4.63e-14` |
| 53--60 | 14,364 | 1.0000 | `3.43e-14` |

| Index | LKB dimension | Fresh words | Explained variance | Maximum error |
|---|---:|---:|---:|---:|
| B4 | 6 | 16,667 | 1.0000 | `4.63e-14` |
| B5 | 10 | 16,667 | 1.0000 | `2.49e-14` |
| B6 | 15 | 16,667 | 1.0000 | `2.09e-14` |
| B7 | 21 | 16,667 | 1.0000 | `2.50e-14` |
| B8 | 28 | 16,666 | 1.0000 | `1.76e-14` |
| B9 | 36 | 16,666 | 1.0000 | `3.43e-14` |

There is no numerical decay at long lengths: the worst discrepancy across the
entire run is `4.63e-14`, well inside the predeclared `1e-9` gate. The accepted
word-stream hash is
`acb4344432ffd86a48f0967f5b31a10a986cb96ea23d83341d3be62f99dd846d`.
The audit replayed and hash-verified all 185,500 earlier ladder examples,
forming 184,981 unique exclusion hashes; it rejected 14 overlaps and accepted
zero.

| Krammer action case | Applications | Share |
|---|---:|---:|
| far identity | 20,567,397 | 32.672% |
| generator before left endpoint | 7,101,888 | 11.282% |
| generator at left endpoint | 7,101,888 | 11.282% |
| adjacent endpoints | 3,259,952 | 5.179% |
| generator strictly between endpoints | 9,812,996 | 15.588% |
| generator before right endpoint | 7,553,732 | 11.999% |
| generator at right endpoint | 7,553,732 | 11.999% |

All seven cases clear the predeclared `1e-4` share gate, so targeted generation
was unnecessary. The faithfulness spot-check used 3,000 pairs of the form
`w` versus `w sigma_i^2 sigma_j^-2` with `i != j`. Every pair has equal writhe
and permutation, while Artin's faithful action on the free group independently
certifies the suffix (and hence the pair) as nontrivial. There were zero
numeric LKB collisions at `1e-10` tolerance; the closest pair was separated by
`1.58e-2` in feature L-infinity distance. This is an empirical specialization
check, while faithfulness of symbolic LKB remains the Bigelow--Krammer theorem.

**Verdict: LKB scale validated.** Every length bucket and index has machine-
precision fidelity, all seven branches are exercised, and the distinct-braid
spot-check has zero collisions. The complete report is
`runs/topology_v3_lkb_scale_fidelity_100k.json`.

### Constant 4x4 YBE solution-landscape audit

This data-free audit asks a separate calibration question: among exact,
invertible, complex `4 x 4` constant braid-form solutions, which Hietarinta
families does random-restart optimization recover? Before any restart, the
implementation converts the nontrivial `H2,3` representative using the
source convention `check_R = P R`, obtains machine-zero vertex and braid
residuals, and exactly recovers the canonical matrix on the round trip.

Each restart learns a complex `R=exp(A)` and nonzero complex
`q=exp(log(q))`, so invertibility is architectural. The loss contains only
the braided YBE and Hecke residuals and consumes zero braid words or knot
labels. Every endpoint receives a Levenberg--Marquardt polish, including the
trivial basin. Only polished zeros below `1e-9` are classified. Published
eigenvalue multiplicities are a fast prefilter; final membership requires a
numerical solution of
`R2 = kappa (Q tensor Q) R1 (Q tensor Q)^-1`, including the Hietarinta
discrete variants. Arbitrary `GL(4)` similarity is never used.

| Outcome | Count | Fraction of all restarts |
|---|---:|---:|
| Independent complex restarts | 1,024 | 100.00% |
| Exact before LM | 40 | 3.91% |
| Exact invertible after LM | 1,013 | 98.93% |
| Not polished to an exact zero | 11 | 1.07% |
| Scalar-identity basin, retained | 839 | 81.93% |
| Exact nontrivial solutions | 174 | 16.99% |

| Confirmed family | Exact endpoints |
|---|---:|
| `H2,1` | 110 |
| `H2,2` | 29 |
| `H0,2` | 16 |
| `H1,2` | 11 |
| `H1,1` | 8 |
| Unassigned exact nontrivial | 0 |

The largest equation residual among accepted exact endpoints is `1.49e-14`;
the largest confirmed family-intertwiner residual is `3.72e-15`. Jacobian
rank/nullity is stored for every polished endpoint. Spectrum-prefiltered,
local-intertwiner-confirmed clustering gives 160 exact gauge orbits: one
839-member scalar orbit, one 16-member `H0,2` orbit, and 158 singletons. The
many singletons are expected because the learned Hecke parameter is
continuous; a Hietarinta family contains many inequivalent parameter orbits.

**Verdict: Hietarinta recovery audit complete.** Every exact nontrivial
endpoint is confirmed inside a known eligible family. The dominance of the
scalar basin is reported, not filtered. Failure to recover the other
Hietarinta families is not evidence that they are absent: the Hecke equation
restricts the findable subset, and finite-restart basin frequency is an
optimizer result rather than a classification theorem. Sources:
[Hietarinta](https://arxiv.org/abs/hep-th/9210067) and the
[modern invertible-family review](https://arxiv.org/abs/2409.05375).
The schema-stable raw report is
`runs/topology_v3_hietarinta_ybe_1024.json`.

The propensity-matched development corpus has 62 training and 21 validation
source pairs, expanded to 248/84 matched view pairs only after the source
split. Exact source and generated-word overlap are both zero. The unchanged
spelling baseline is 0.5278 AUC; its orientation-free shortcut strength is
also 0.5278 and passes the predeclared 0.60 ceiling. All 83 named negatives
survive the Alexander/Fox/Bennequin/S3/A4 gates, while exact Jones is non-unit
on 83/83 negatives and unit on 83/83 certified unknot controls.

The topology-free d=8 pre-Jones model reaches source-aggregated validation
AUCs of 0.7868, 0.8413, and 0.8073 at seeds 42/43/44. The seed-42 row/source
AUCs are 0.7470/0.7868, with source accuracy 0.6905, F1 0.6667, and paired
ranking 0.8571. Its explicitly non-deployment Jones-feature upper bound reaches
row/source AUC 0.9493/0.9773. Every replication passes its validation gate;
no test set was created or evaluated. These are within-family development
results, not blind or unseen-family results.

The exact Jones audit in `runs/topology_v3_jones_audit.json` gives:

- 83/83 certificates on the Alexander-trivial K11n34/K11n42 families and
  their mirrors;
- 0/83 false non-unknot certificates on independently certified complex
  unknots;
- 2.25 ms median time per named hard negative in the recorded run.

The bounded 256-pair/128-pair validation pilot selected the d=8
scale-preserving Jones-fused ablation at 0.7811 validation AUC, compared with
0.5267, 0.4709, and 0.4409 for the topology-free d=6/8/12 runs. These are
development figures, not test results. The gate correctly failed because:

- the selected AUC was below 0.90;
- the full spelling baseline was still 0.7789 AUC;
- all validation negatives were already exactly Fox-certified, leaving no
  negative class on which to measure a learned post-certificate residual.

Consequently `test_evaluated` is false in both the report and checkpoint. The
pilot remains invalid as a residual result. The pre-Jones experiment above
addresses this by using non-unknots that survive every cheaper exact gate,
while retaining Jones after the neural estimate as a safety certificate.
Training longer on the old pilot would still measure approximation of known
Fox certificates rather than improvement of the residual detector.

### Shortcut-matched development subset

`shortcut_data.py` keeps complete positive/negative pairs whose presentations
are closest under the unchanged signed unigram/bigram feature map. The
threshold is the fixed 15th percentile of training-pair distances; validation
labels are not used to fit it. The resulting development artifact retains 750
training pairs and 145 validation pairs and lowers the same spelling-logistic
baseline from 0.7789 to 0.5745 AUC. No test rows are loaded or copied.

This is a valid pre-cascade shortcut-resistant benchmark, but it is still not
a learned-residual benchmark. Every retained negative has a stored exact Fox
certificate, so exact-negative removal leaves 750/145 unresolved positives
and zero negatives. ROC-AUC for that one-class residual is undefined. The
artifact records `pre_cascade_shortcut_passed=true`,
`learned_residual_ready=false`, and an explicit unevaluated-test status.
The separate `topology_v3_prejones_development.json` artifact supplies the
required two-class pre-Jones population; it does not relabel this older
Fox-certified corpus.

## Reproduction

```bash
# Mathematical and integration tests
PYTHONPATH=.. /usr/local/bin/python3 -m pytest -q \
  tests/test_topology_unknot_v3.py

# Exact hard-negative/soundness audit
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.audit_jones

# Exact B3 Burau/Jones fidelity harness (100,000 fresh words)
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.burau_harness

# General exact-representation ladder (Z, S_n, Burau B2--B9, LKB)
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.fidelity_ladder --profile full

# Scaled LKB audit (100,000 B4--B9 words plus 3,000 collision pairs)
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.fidelity_ladder.lkb_scale \
  --profile full --faithfulness-pairs 3000 --batch-size 256

# Complex 4x4 YBE/Hecke landscape (1,024 restarts, no data)
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.search_hietarinta --profile full

# Validation-only bounded ablation
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.train_residual \
  --epochs 6 --batch_size 32 \
  --max_train_pairs 256 --max_validation_pairs 128 \
  --feature_modes none jones \
  --run_name topology_v3_residual_pilot_seed42

# Rebuild the shortcut-matched development-only data
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.shortcut_data

# Build and train the pre-Jones development experiment
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.prejones_data
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.train_prejones
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.aggregate_prejones --overwrite

# Family-held-out length-60 formulation and training-only Jones teacher
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.jones_distill --overwrite
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.prejones_family_data --overwrite
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.train_prejones_family \
  --jones_distillation runs/topology_v3_jones_distill_seed42.pt \
  --seed 42 --epochs 30 --curriculum 50 60 \
  --run_name topology_v3_prejones_family_distilled_tuned_seed42

# Exact Jones denominator on the unchanged family-held-out split
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.evaluate_family_jones --overwrite

# 100,000 fresh-braid Jones student fidelity audit through B9
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.evaluate_jones_fidelity \
  --maximum_strands 9 --teacher_workers 4 \
  --output runs/topology_v3_jones_student_fidelity_b2_b9_100k.json

# Prove that the preceding audit used the pre-fine-tuning checkpoint
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.audit_jones_provenance

# One-run B3-only saturation experiment: 100k train + 25k validation
PYTHONPATH=.. /usr/local/bin/python3 -m \
  markov_equivalence.topology_unknot_v3.jones_distill \
  --seed 314159 --examples 125000 --maximum_strands 3 \
  --fixed_braid_index 3 --training_limits 100000 --epochs 20 \
  --run_name topology_v3_jones_b3_saturation_seed314159
```
