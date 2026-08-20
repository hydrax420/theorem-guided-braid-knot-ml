# Khovanov homology oracles (paper 2, Phase 0)

Paper 1 learned whether the Plamenevskaya element $\psi$ vanishes — one bit
about a Khovanov-theoretic object. Paper 2 asks whether the *bigraded
Khovanov homology itself* can be predicted from a braid word. This directory
holds the ground-truth machinery that everything downstream depends on.

Phase 0 exists because of paper 1's audit: a label-parsing bug (NaN read as
"$\psi \neq 0$") manufactured a striking false result that survived into a
draft. The response is to gate the oracle **before** generating any labels,
against checks it cannot satisfy by accident.

## Two oracles

| | `reference.py` | `oracle_khoca.py` |
|---|---|---|
| what | naive cube of $2^c$ resolutions | wrapper around khoca (Lewark), C++ |
| role | auditable second opinion | fast workhorse |
| coefficients | $\mathbb{Q}$ (exact) or $\mathbb{F}_p$ | $\mathbb{Z}$, with torsion |
| reach | chain dimension $\lesssim 10^5$ | far beyond |
| shares code with the other | none | none |

The point of keeping both is that they are independent. `reference.py` is
slow enough to be useless as a workhorse but short enough to read line by
line; khoca is a different research group's implementation in a different
language. Agreement between them is evidence; either alone is not.

### Conventions

`reference.py` fixes the convention used throughout the project:

- $i = |r| - n_-$ (homological), $j = \deg(v) + |r| + n_+ - 2n_-$ (quantum)
- the 0-smoothing of a **positive** generator is the identity tangle

That choice puts the oriented resolution of a braid closure at homological
grading 0, which is where $\psi = x \otimes \cdots \otimes x$ lives — so
paper 2's gradings line up with paper 1's by construction.

khoca uses different conventions, and **two different ones**: its `t` is
$-i$ for the free part but $1 - i$ for torsion. The offset is genuine (it is
the same shift that makes the mirror rule for torsion $(i,j) \mapsto
(1-i,-j)$), and it was established by running khoca against published
integral tables, not read off documentation. `verify_convention()`
re-derives both at run time so that a future khoca release changing its
output fails loudly instead of silently mirroring every label.

## The gate

```bash
python3 -m khovanov.audit_phase0 --samples 60
```

Six checks, in increasing strength:

1. **published** — exact bigraded tables for the unknot, both trefoils and
   the figure-8, plus the total-rank law for $T(2,n)$.
2. **mirror** — $\mathrm{Kh}^{i,j}(\bar K) = \mathrm{Kh}^{-i,-j}(K)$.
3. **markov** — Kh is constant on Markov orbits. The strongest internal
   check: conjugation and (de)stabilisation change the word completely while
   preserving the closure's link type, and nothing in the implementation
   forces the resulting tables to match.
4. **euler** — the graded Euler characteristic is exactly divisible by
   $q + q^{-1}$, and the resulting reduced Jones polynomial at $q = i$
   reproduces the determinant computed from spherogram's Seifert matrix.
   Almost any error in the cube, the gradings, or the differential destroys
   divisibility, so this is a sharp check that costs nothing.
5. **thin** — alternating knots are thin (Lee): width 2, total rank
   $\det + 1$. Uniform sampling almost never produces alternating diagrams
   (the first run found two), so this check draws from a dedicated sampler
   that fixes each generator's sign by the parity of its index, which makes
   the closure alternating by construction.
6. **khoca** — agreement with the independent implementation.

Checks 4 and 5 compare against spherogram/SnapPy, which shares no code with
this package; check 6 compares against a different research group's.

Skips are counted and reported separately in the JSON report, never folded
into the pass count — a computation that was too big to attempt must not
read as one that passed.

## Full support is required (a Phase 0 finding)

The first full gate run failed on exactly one class of word, and all three
symptoms had the same cause: **words that do not use every generator**.

`[2,2,2]` lives in $B_3$ under the minimal-support convention, its first
strand never crosses anything, and its closure is the trefoil *split union an
unknot*. Our reference correctly returns
$\mathrm{Kh}(3_1) \otimes \mathrm{Kh}(\text{unknot})$: rank 8, width 3, and a
graded Euler characteristic divisible by an extra $(q + q^{-1})$, so
$|V(-1)| = 0$ rather than the trefoil's determinant 3.

spherogram and khoca both drop crossing-free strands and read the same word
as the trefoil alone. Neither convention is wrong; they are simply different
links, and comparing across them produced:

- 2 determinant mismatches (check 4),
- 1 "alternating knot is not thin" failure (check 5),
- khoca aborting outright (it enforces the condition itself: *"all strands of
  a braid must have at least one crossing"*).

So **datasets are restricted to full-support words** (`has_full_support`).
This costs nothing — closures with split unknot components have homology
determined by the smaller link — and makes all three tools agree on what
link a word denotes. `test_split_unknot_component_is_kept` pins our reading
so it cannot drift silently.

The general lesson is the paper 1 lesson again: the dangerous bug is not the
one that crashes, it is the one where two tools quietly mean different things
by the same input.

## Cost model

The reference oracle's cost is the total chain dimension $\sum_r 2^{k(r)}$,
not the braid length: a long word on few strands is often much cheaper than
a short word on many. `chain_dimension(word)` reports it, and
`khovanov_homology(word, max_dimension=N)` raises `TooLarge` rather than
running away. Roughly 20k dimension takes 0.5 s, so the default audit budget
of 60,000 is about 1.5 s per word.

The whole exhaustive $B_4$, $L \le 7$ census sits far below that budget,
so the reference oracle alone can label paper 1's headline benchmark. khoca
is what makes Phase 4's long braids reachable.

## Phase 1: labelling the census

```bash
python3 -m khovanov.build_dataset --smoke     # 500 rows first
```

```bash
python3 -m khovanov.build_dataset             # the full census, ~9 min
```

```bash
python3 -m khovanov.build_splits --sample 400
```

`build_dataset.py` labels every braid word in the exhaustive $B_4$, $L \le 7$
census with its bigraded Khovanov homology (khoca, ~200 rows/s across 10
workers) and carries paper 1's $\psi$ labels through on the same row, so the
two corpora join without a merge step. Every row is checked as it is
produced — full support, exact divisibility of the Euler characteristic, and
a real integer $V(-1)$ — and a row failing any check goes to the failure
list rather than being silently dropped or silently kept.

`build_splits.py` audits those labels and then partitions them. Its three
checks are divisibility (re-derived independently of the builder), a random
sample recomputed with the naive-cube reference oracle, and **within-knot
consistency**: Kh is a knot invariant, so every braid word in a knot group
must carry a bit-identical table. That last check runs over the whole corpus
and nothing in the pipeline forces it to pass.

Groups are keyed by the Jones polynomial, read off each label's own Euler
characteristic. That is a true knot-type key here (every closure has at most
7 crossings, well inside the range where Jones separates knots) and is
strictly stronger than the $\psi$ pipeline's `split_by_knot`, which collapses
only cyclic rotations and therefore leaves the same knot in train and test
under a different braid word.

### Result: labels clean, corpus unusable (finding)

All 111,920 rows labelled, **0 failures**, at 141 rows/s. Every audit check
passed, including within-knot consistency across all 22 groups — which also
confirms the Jones key never merged two knots with different Kh tables.

An incidental confirmation that the labels behave correctly under chirality:
group sizes come out in near-perfect mirror pairs (`16016, 16016`;
`1316, 1316`; `504, 504`; …), with the unpaired groups being the
amphichiral ones.

But the corpus cannot carry the experiment:

- **22 knot types** (11 up to mirror) across 111,920 rows;
- **100% width 2** — not a defect: every knot with at most 7 crossings is
  alternating, hence thin by Lee, so thickness is a *constant* here (the
  first non-alternating knot is $8_{19}$);
- the **unknot alone is 58.2%** of rows, and the top 3 groups are 86.8%;
- a knot-aware split gives 14/4/4 groups, which lands as **val 60.4%,
  test 1.7% of rows**.

`build_splits.py` refuses both failure modes: an empty split, and — the one
that actually bit — a split whose *group* fractions are exact but whose
*row* shares are unusable. The first version of this audit reported "gate
passed" while handing back that 1.7% test set. A gate that passes an
unusable artefact is worse than no gate, so the split file is now not
written at all when the balance check fails.

### Corpus design: parity and length (finding)

**Parity.** For $B_n$, the closure is a knot iff the induced permutation is an
$n$-cycle, which has parity $n-1$; a word of length $L$ has parity $L$. So
knots exist **only when $L \equiv n-1 \pmod 2$** — verified exactly on 16
(n, L) combinations, where the wrong parity gives a 0% knot rate. This is
why the census contains only odd lengths 3, 5, 7, and it constrains every
future sampling grid.

**Length buys diversity.** Distinct knot types per 150 sampled knots:

| strands | length | types | thick | unknot | max rank |
|---|---|---|---|---|---|
| 4 | 7 | 14 | 0.0% | 59.3% | 16 |
| 5 | 12 | 37 | 0.7% | 26.0% | 40 |
| 5 | 18 | 74 | 7.3% | 16.7% | 240 |
| 7 | 24 | 92 | 5.3% | 11.3% | 816 |

At $(5, 18)$ roughly half of sampled knots are distinct types, thick knots
appear at a usable rate, and the unknot has stopped dominating. That is the
regime a real benchmark has to live in; $L \gtrsim 18$ is the working
recommendation. Max rank growing 16 → 816 also confirms the output space is
genuinely large there, so the task is structured regression rather than the
22-class problem the census presents.

Scaling up is a sampling problem, not a compute problem — khoca is fast, but
$B_4$ at $L = 12$ already has $\sim 2 \times 10^9$ words, so the larger
corpus must be sampled rather than exhaustively enumerated.

## The sampled B5/L18 corpus

```bash
python3 -m khovanov.build_corpus --smoke
```

```bash
python3 -m khovanov.build_corpus --target 60000
```

This is the corpus paper 2 actually trains on. $B_5$ at $L = 18$ cannot be
enumerated ($8^{18}$ words), so `build_corpus.py` samples: uniformly over
words, keeping those with full support whose closure is a knot, deduplicated
by word. Both constraints are enforced before sampling starts — a
wrong-parity request is rejected with the arithmetic rather than left to
spin at a 0% acceptance rate.

Sampling is uniform over *words*, not over knot types, so the corpus inherits
whatever knot distribution random braids induce and the tail of rare knots is
thin. The summary reports the realised distribution rather than implying
otherwise.

**No $\psi$ labels here.** Baldwin's solver is exponential and stalls past
$L \approx 15$, so the cross-paper $\psi$ questions (the $\psi \leftrightarrow s$
experiment, the transfer test) have to stay on the census, which carries both
labels on one row. This corpus is Khovanov-only by necessity.

`build_dataset.py` and `build_corpus.py` share `labelling.py`, so the census
and the corpus write the same schema and run the same per-row checks, and
`build_splits.py` works on either:

```bash
python3 -m khovanov.build_splits --labels runs/khovanov_b5_L18_labels.jsonl
```

## Phase 2: the bar, fixed before any model existed

```bash
python3 -m khovanov.baselines
```

Four baselines reading only the braid word. The best is nearest-neighbour on
signed unigram/bigram counts at **support F1 0.3943**. Notably **no baseline
beats a constant predictor on total rank**, so the rank metrics carry their
trivial references everywhere.

Total rank is heavy-tailed (median 8, mean 21, max 1586), so absolute error is
dominated by a few enormous knots. `metrics.py` therefore reports a
**log-scale** rank error as well, summarised as `rank_fold_error` =
exp(mean |log error|): the typical *multiplicative* miss, where 2.0 means "out
by a factor of two" regardless of the knot's size. The two scales disagree in
practice, and reporting only one would have misread the results.

A **caveat on exact match**: when groups are keyed by the Kh table (the
leakage-safe setting) the "seen table" population is empty by construction, so
the seen/unseen decomposition carries no information and `exact_match_unseen`
is simply the exact-match rate.

Jones determinacy is measured directly rather than through a model: Kh is
determined by its own decategorification on **96.0%** of Jones classes here
(150 of 3745 carry more than one table).

## Phase 3: architecture and results

```bash
python3 -m khovanov.train --epochs 30 --seed 42 --experts trace --trace-dim 32 --trace-init-scaling sqrt
```

```bash
python3 -m khovanov.aggregate --seeds 42 1 2
```

| configuration | support F1 | params |
|---|---|---|
| lexical baseline | 0.3943 | — |
| gated fusion (3 seeds) | 0.5218 ± 0.0093 | 737,841 |
| sequence expert alone | 0.5239 | 524,730 |
| **trace expert, d=32 (3 seeds)** | **0.5764 ± 0.0162** | **174,966** |

The conjugation-invariant trace expert alone beats the two-expert fusion on
support F1 using 4.2× fewer parameters — paper 1's "built-in symmetry beats
capacity" result reproducing on a structured target.

What does **not** work, at any configuration tried: **exact table match is
0.0000**, and thickness never rises near its 0.933 majority baseline (best
0.208). The gate and the Euler-consistency loss are both neutral.

### Two numerical traps (they produced two wrong conclusions)

Both nearly killed the result, and both were implementation bugs rather than
findings:

1. **Unbounded matrix powers.** The readout needs $\mathrm{Tr}(M^k)$ up to
   $k=d$, and $M$ is a product of ~18 generator matrices. Unconstrained,
   $\|M^d\|$ reaches $10^{21}$ at $d=32$ and overflows at $d=64$ — NaN from the
   first epoch. Generators are now `exp(skew-symmetric)`, hence orthogonal, so
   $|\mathrm{Tr}(M^k)| \le d$ at every power.
2. **Initialisation not scaled with $d$.** The rotation angle of
   `exp(skew)` grows like $\sqrt{d}$, so a fixed init gives angle 0.21 at
   $d=4$ and 1.09 at $d=64$, collapsing the traces toward zero (47% of them
   near zero at $d=64$). With `--trace-init-scaling sqrt` every width starts
   in the same regime.

Before these fixes the $d$-sweep read flat at baseline for every width except
$d=8$; after them, all $d \ge 8$ reach ~0.57 and only $d=4$ is genuinely too
narrow. A 3-seed run had *confirmed* the wrong number to tight variance
(0.3966 ± 0.0028) — seed agreement measures reproducibility, not correctness.

### Training stability: width fixes it (40 seeds per arm)

```bash
python3 -m khovanov.collapse_rate --tag sqrt_d32
```

```bash
python3 -m khovanov.plot_distribution
```

| | collapse rate | healthy F1 | worst run |
|---|---|---|---|
| $d=8$ | **8/40 = 20%** | 0.5662 ± 0.0256 | 0.4667 |
| $d=32$ | **0/40 = 0%** | 0.5782 ± 0.0087 | 0.5539 |

Fisher exact, two-sided: **p = 0.0053**. A collapsed run lands on the lexical
baseline with a *plateaued* loss, so it is a stable degenerate solution rather
than slow convergence; the saved checkpoints make it directly inspectable.

Two cautions on how to state this:

- 0/40 bounds the $d=32$ rate below **7.5%** at 95% — it is not "never", and
  no amount of sampling reaches zero.
- The distribution is *mostly* bimodal, not perfectly: two of the forty $d=8$
  runs land at 0.467 and 0.477, between the collapsed cluster (0.394–0.416)
  and the healthy band (0.55+). `plot_distribution.py` draws every run as one
  dot so this is read off the figure rather than hidden by bin edges.

Sample size mattered here. At 15 seeds per arm the same effect sat at
p = 0.224 and was unusable; the $d=8$ rate itself read 33% from three seeds
before settling at 20% from fifteen onward.

## Install

khoca needs GMP and PARI, and on Apple Silicon a single-architecture build:

```bash
brew install gmp pari
```

```bash
CPATH=/opt/homebrew/include LIBRARY_PATH=/opt/homebrew/lib ARCHFLAGS="-arch arm64" /Library/Frameworks/Python.framework/Versions/3.14/bin/python3 -m pip install khoca
```

khoca 1.5 also calls `py.io.StdCaptureFD`, which the modern `py`
distribution no longer ships. `oracle_khoca.py` attaches an equivalent
file-descriptor capture to the installed module rather than downgrading
`py` project-wide.
