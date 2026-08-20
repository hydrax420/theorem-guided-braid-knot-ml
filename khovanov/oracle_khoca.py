#!/usr/bin/env python3
"""
khovanov/oracle_khoca.py -- thin wrapper around khoca, the independent oracle.

khoca (Lukas Lewark) is a C++ knot-homology calculator that shares no code
with ``khovanov.reference``. It is the fast workhorse; the reference cube is
the auditable second opinion. Their agreement is the Phase 0 gate.

Grading convention
------------------
khoca returns quadruples ``[t, q, torsion, coefficient]``. Its ``t`` is the
NEGATIVE of the homological grading used in ``khovanov.reference``; its ``q``
agrees with ours. This is read off its own documented output for the positive
trefoil (``t^-3q^9 + t^-2q^5 + t^0q^1 + t^0q^3``) against the published table
(Kh at (i,j) = (0,1), (0,3), (2,5), (3,9)), and ``verify_convention()`` below
re-derives it at run time rather than trusting this comment.

The raw list is bookkeeping, not a reduced answer: the same (t, q, torsion)
can appear several times, including with coefficient 0 or -1. Coefficients
must be summed per key and zeros dropped.

Install (macOS, Apple Silicon)::

    brew install gmp pari
    CPATH=/opt/homebrew/include LIBRARY_PATH=/opt/homebrew/lib \\
    ARCHFLAGS="-arch arm64" pip install khoca
"""

from __future__ import annotations

import os
import sys
import tempfile
import types
from collections import defaultdict

_CALCULATOR = None


class _StdCaptureFD:
    """Minimal stand-in for ``py.io.StdCaptureFD``.

    khoca 1.5 captures the C library's output through ``py.io.StdCaptureFD``,
    which the modern ``py`` distribution no longer ships (what is installed is
    the pytest compatibility stub). Downgrading ``py`` project-wide to get one
    class back would be a heavier change than the problem warrants, so we
    attach an equivalent to the existing module instead: capture is at the
    file-descriptor level, which is what khoca needs, since the output comes
    from compiled code rather than from Python's ``sys.stdout``.
    """

    def __init__(self, out=True, err=True, in_=False):
        self._done = False
        sys.stdout.flush()
        self._tmp = tempfile.TemporaryFile(mode='w+b')
        self._saved_fd = os.dup(1)
        os.dup2(self._tmp.fileno(), 1)

    def reset(self):
        if self._done:
            return '', ''
        self._done = True
        sys.stdout.flush()
        os.dup2(self._saved_fd, 1)
        os.close(self._saved_fd)
        self._tmp.seek(0)
        captured = self._tmp.read().decode('utf-8', 'replace')
        self._tmp.close()
        return captured, ''


def _install_py_shim():
    """Give the installed ``py`` module an ``io.StdCaptureFD`` if it lacks one."""
    try:
        import py
    except ImportError:
        py = types.ModuleType('py')
        sys.modules['py'] = py
    if not hasattr(py, 'io') or not hasattr(getattr(py, 'io', None),
                                            'StdCaptureFD'):
        py.io = types.SimpleNamespace(StdCaptureFD=_StdCaptureFD)


def khoca_available():
    """True if khoca can be imported and instantiated."""
    try:
        _get_calculator()
    except Exception:
        return False
    return True


def _get_calculator():
    global _CALCULATOR
    if _CALCULATOR is None:
        _install_py_shim()
        from khoca import InteractiveCalculator
        _CALCULATOR = InteractiveCalculator()
    return _CALCULATOR


def _parse_free(quadruples):
    """Free part: khoca's t is minus our homological grading."""
    totals = defaultdict(int)
    for t_deg, q_deg, tors, coeff in quadruples:
        if tors:
            continue
        totals[(-t_deg, q_deg)] += coeff
    return {key: value for key, value in totals.items() if value}


def _parse_torsion(quadruples):
    """Torsion part: khoca's t is 1 minus our homological grading.

    The offset is real, not a typo. Torsion of Kh^{i,j} shows up one
    homological degree away from where the free part does -- the same shift
    that makes the mirror rule for torsion (i, j) -> (1 - i, -j) rather than
    (-i, -j). It was established by running khoca on knots whose integral
    Khovanov homology is published: the right trefoil's Z/2 sits in
    Kh^{3,7} and khoca reports it at t = -2, and T(2,5)'s Z/2 summands sit
    in Kh^{3,9} and Kh^{5,13}, reported at t = -2 and t = -4.

    Returns {(i, j): {order: count}}.
    """
    totals = defaultdict(int)
    for t_deg, q_deg, tors, coeff in quadruples:
        if not tors:
            continue
        totals[(1 - t_deg, q_deg, tors)] += coeff
    out = defaultdict(dict)
    for (i, j, order), count in totals.items():
        if count:
            out[(i, j)][order] = count
    return dict(out)


def khovanov_and_torsion(word):
    """Both parts from a *single* khoca run: (free, torsion).

    Calling ``khovanov_via_khoca`` and ``torsion_via_khoca`` separately runs
    the whole computation twice, which is pure waste -- khoca returns the
    free and torsion summands in one result. Bulk labelling should use this.
    """
    calculator = _get_calculator()
    result = calculator(tuple(int(g) for g in word))
    if not result or len(result) < 2:
        return None, None
    unreduced = result[1]
    return _parse_free(unreduced), _parse_torsion(unreduced)


def khovanov_via_khoca(word):
    """Free part of unreduced Khovanov homology over Q, as {(i, j): dim}."""
    free, _torsion = khovanov_and_torsion(word)
    return free


def torsion_via_khoca(word):
    """Torsion of unreduced Khovanov homology, as {(i, j): {order: count}}.

    Kh's generic Z/2 torsion is one of the Phase 5 prediction targets, and it
    is invisible to the rational reference calculator, so this is the only
    source for it.
    """
    _free, torsion = khovanov_and_torsion(word)
    return torsion


def verify_convention():
    """Re-derive the grading convention against published tables.

    Returns (ok, detail). Called by the Phase 0 audit so that a future khoca
    release changing its output convention fails loudly instead of silently
    producing mirrored labels -- the class of bug that cost paper 1 a draft.
    """
    free = {
        'trefoil_rh': ([1, 1, 1],
                       {(0, 1): 1, (0, 3): 1, (2, 5): 1, (3, 9): 1}),
        'figure_8': ([1, -2, 1, -2],
                     {(-2, -5): 1, (-1, -1): 1, (0, -1): 1,
                      (0, 1): 1, (1, 1): 1, (2, 5): 1}),
    }
    for name, (word, expected) in free.items():
        got = khovanov_via_khoca(word)
        if got != expected:
            return False, f'free {name}: expected {expected}, khoca gave {got}'

    torsion = {
        'trefoil_rh': ([1, 1, 1], {(3, 7): {2: 1}}),
        'torus_2_5': ([1, 1, 1, 1, 1], {(3, 9): {2: 1}, (5, 13): {2: 1}}),
    }
    for name, (word, expected) in torsion.items():
        got = torsion_via_khoca(word)
        if got != expected:
            return False, (f'torsion {name}: expected {expected}, '
                           f'khoca gave {got}')
    return True, 'free and torsion conventions verified on 3_1, 4_1, T(2,5)'


if __name__ == '__main__':
    import sys
    if not khoca_available():
        print('khoca is not installed')
        raise SystemExit(1)
    ok, detail = verify_convention()
    print('convention check:', 'PASS' if ok else 'FAIL', '--', detail)
    word = [int(a) for a in sys.argv[1:]] or [1, 1, 1]
    print('word    ', word)
    print('Kh free ', sorted(khovanov_via_khoca(word).items()))
    print('torsion ', sorted(torsion_via_khoca(word).items()))
    raise SystemExit(0 if ok else 1)
