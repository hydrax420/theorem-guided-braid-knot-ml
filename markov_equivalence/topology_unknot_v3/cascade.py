"""Certificate-safe exact v3 cascade with Jones before any learned model."""

from __future__ import annotations

from markov_equivalence.topology_unknot.certificates import (
    topology_certificate_cascade,
)
from markov_equivalence.topology_unknot_v3.jones import (
    jones_nontriviality_certificate,
)


def topology_v3_certificate_cascade(
        word, finite_groups=("S3", "A4"), assignment_budget=100_000):
    """Run sound one-sided gates; invariant equality always abstains."""
    base = topology_certificate_cascade(
        word, finite_groups=finite_groups,
        assignment_budget=assignment_budget)
    if base["certified"]:
        return {
            "decision": "certified_nonunknot",
            "certified": True,
            "certificate_direction": "nonunknot",
            "source": "v2_exact_cascade",
            "base_cascade": base,
            "jones": {"status": "not_run_prior_exact_certificate"},
        }
    certificate = jones_nontriviality_certificate(word)
    if certificate is not None:
        return {
            "decision": "certified_nonunknot",
            "certified": True,
            "certificate_direction": "nonunknot",
            "source": "exact_jones_polynomial",
            "base_cascade": base,
            "jones": {
                "status": "certified_nontrivial", "certificate": certificate},
        }
    return {
        "decision": "unresolved",
        "certified": False,
        "certificate_direction": None,
        "source": None,
        "base_cascade": base,
        "jones": {
            "status": "unit_polynomial_abstention",
            "reason": (
                "Jones polynomial equal to one does not prove the unknot")},
    }
