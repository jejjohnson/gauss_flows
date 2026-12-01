"""Information-theoretic measures.

Entropy, total correlation, mutual information, KL divergence and negentropy.
"""

from __future__ import annotations

from gauss_flows_models._src.info_theory import (
    entropy,
    entropy_reduction,
    gaussian_entropy,
    gaussian_kl_divergence,
    gaussian_mutual_information,
    gaussian_total_correlation,
    information_reduction,
    kl_divergence,
    kl_divergence_reduction,
    mutual_information,
    negentropy,
    total_correlation,
    total_correlation_reduction,
)


__all__ = [
    "entropy",
    "entropy_reduction",
    "gaussian_entropy",
    "gaussian_kl_divergence",
    "gaussian_mutual_information",
    "gaussian_total_correlation",
    "information_reduction",
    "kl_divergence",
    "kl_divergence_reduction",
    "mutual_information",
    "negentropy",
    "total_correlation",
    "total_correlation_reduction",
]
