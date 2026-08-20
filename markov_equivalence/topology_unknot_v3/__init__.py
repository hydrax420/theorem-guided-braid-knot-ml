"""Topology-informed residual encoder experiments for unknot detection.

This package is deliberately isolated from the frozen ``unknot_detector_v1``
release and from the verifier-bounded ``topology_unknot`` v2 package.
"""

from .model import (
    StableUnimodularTraceEncoder,
    StableUnimodularUnknotClassifier,
    TopologyFusedUnknotClassifier,
)
from .jones import (
    jones_nontriviality_certificate,
    jones_polynomial,
    multi_point_jones_features,
)
from .cascade import topology_v3_certificate_cascade

__all__ = [
    "StableUnimodularTraceEncoder",
    "StableUnimodularUnknotClassifier",
    "TopologyFusedUnknotClassifier",
    "jones_nontriviality_certificate",
    "jones_polynomial",
    "multi_point_jones_features",
    "topology_v3_certificate_cascade",
]
