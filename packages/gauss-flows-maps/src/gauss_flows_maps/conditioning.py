"""Conditioning: the ``Conditioner`` wrapper, conditioners and time-and-control vectors.

A conditioner is a layer ``(h, c) -> y`` that transforms an inner activation ``h``
with a code ``c``: `ConcatConditioner`, `AffineModulation` and `HyperLinear`, and
`zero_readout`, which starts a readout layer at a fixed output.
"""

from __future__ import annotations

from gauss_flows_maps._src.conditioners import (
    AbstractConditioner,
    AffineModulation,
    ConcatConditioner,
    HyperLinear,
    zero_readout,
)
from gauss_flows_maps._src.conditioning import (
    pack_time_control,
    time_control_cond_shape,
    unpack_time_control,
)
from gauss_flows_maps._src.transforms.bijections.conditioner import (
    Conditioner,
)


__all__ = [
    "AbstractConditioner",
    "AffineModulation",
    "ConcatConditioner",
    "Conditioner",
    "HyperLinear",
    "pack_time_control",
    "time_control_cond_shape",
    "unpack_time_control",
    "zero_readout",
]
