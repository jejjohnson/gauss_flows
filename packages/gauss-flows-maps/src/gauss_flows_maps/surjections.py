"""Surjections and stochastic transforms of the SurVAE taxonomy, with their bases."""

from __future__ import annotations

from gauss_flows_maps._src.transforms.base import (
    AbstractStochastic,
    AbstractSurjection,
)
from gauss_flows_maps._src.transforms.stochastic import (
    VAE,
    StochasticPermutation,
)
from gauss_flows_maps._src.transforms.surjections import (
    Augment,
    SimpleAbsSurjection,
    SimpleMaxPoolSurjection2d,
    SimpleSortSurjection,
    Slice,
)


__all__ = [
    "VAE",
    "AbstractStochastic",
    "AbstractSurjection",
    "Augment",
    "SimpleAbsSurjection",
    "SimpleMaxPoolSurjection2d",
    "SimpleSortSurjection",
    "Slice",
    "StochasticPermutation",
]
