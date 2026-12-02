"""Conditioning layers `c(h, z) → y` that transform an inner activation `h`.

Each layer draws on a context or latent code `z`. The concrete conditioners are
`ConcatConditioner`, `AffineModulation` and `HyperLinear`, moved from geonnax
(`geonnax/_src/conditioning/_conditioners.py` at `91efd7c`); `ConcatConditioner` and
`AffineModulation` start as the identity in `h` for every code, and `zero_readout`
gives the same start to any readout layer.
"""

from __future__ import annotations

import math
from typing import Literal

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray


GammaActivation = Literal["one_plus_tanh", "exp", "softplus", "identity"]


_GAMMA_ACTIVATIONS: tuple[str, ...] = ("one_plus_tanh", "exp", "softplus", "identity")


# r₀ = σ⁻¹(1) for each scale map σ, the raw scale at which γ = 1
_GAMMA_IDENTITY_RAW: dict[str, float] = {
    # 1 + tanh(0) = 1
    "one_plus_tanh": 0.0,
    # e⁰ = 1
    "exp": 0.0,
    # log(1 + e^(log(e − 1))) = 1
    "softplus": math.log(math.expm1(1.0)),
    # γ = r
    "identity": 1.0,
}


def _apply_gamma(raw: Array, kind: str) -> Array:
    """Map the raw scale `raw_γ` to the positive scale `γ` named by `kind`."""
    if kind == "one_plus_tanh":
        # γ = 1 + tanh(raw_γ)
        return 1.0 + jnp.tanh(raw)
    if kind == "exp":
        # γ = exp(raw_γ)
        return jnp.exp(raw)
    if kind == "softplus":
        # γ = softplus(raw_γ)
        return jax.nn.softplus(raw)
    if kind == "identity":
        # γ = raw_γ
        return raw
    raise ValueError(
        f"gamma_activation must be one of {_GAMMA_ACTIVATIONS}; got {kind!r}."
    )


def zero_readout[Net: (eqx.nn.Linear, eqx.nn.MLP)](
    net: Net,
    *,
    bias: ArrayLike = 0.0,
    scale: float = 0.0,
) -> Net:
    """Scale a readout's weight by `scale` and set its bias to `bias`.

    The readout is `net` itself when it is an `eqx.nn.Linear`, or the last layer of
    an `eqx.nn.MLP`. With `scale = 0` the readout returns `bias` for every input,

        g(e) = (scale · W) e + bias = bias,

    so a layer that reads its parameters from `g` starts at the value `bias` gives
    it (the adaLN-Zero rule of Peebles and Xie, 2023). The weight still learns from
    the first step, since ∂L/∂W = (∂L/∂g) eᵀ is not zero; a small `scale` such as
    1e-2 also keeps a gradient to the layers before the readout at step 0.

    Args:
        net: An `eqx.nn.Linear`, or an `eqx.nn.MLP` whose last layer is the readout.
        bias: The readout's new bias, broadcast to the bias's shape.
        scale: The factor on the readout's weight.

    Returns:
        A copy of `net` whose readout has weight `scale · W` and bias `bias`.

    Raises:
        ValueError: If the readout has no bias (`use_bias=False`).

    Shape:
        ``bias``: a scalar, or the readout's output shape.

    References:
        Peebles, W. and Xie, S. (2023). Scalable diffusion models with
        transformers. ICCV.

    Examples:
        A linear readout that returns its bias for every input:

        >>> import jax.numpy as jnp, jax.random as jr, equinox as eqx
        >>> from gauss_flows_maps.conditioning import zero_readout
        >>> readout = zero_readout(eqx.nn.Linear(3, 2, key=jr.key(0)), bias=1.0)
        >>> readout(jnp.arange(3.0))
        Array([1., 1.], dtype=float32)

        The last layer of an MLP, with a small weight kept:

        >>> mlp = eqx.nn.MLP(3, 2, width_size=8, depth=2, key=jr.key(0))
        >>> small = zero_readout(mlp, scale=1e-2)
        >>> bool(jnp.allclose(small.layers[-1].weight, 1e-2 * mlp.layers[-1].weight))
        True
    """
    if isinstance(net, eqx.nn.MLP):
        last = net.layers[-1]
        last = zero_readout(last, bias=bias, scale=scale)
        layers = (*net.layers[:-1], last)
        return eqx.tree_at(lambda m: m.layers, net, layers)
    if net.bias is None:
        raise ValueError("zero_readout needs a readout bias; got use_bias=False.")
    # W ← scale · W
    weight = scale * net.weight
    # b ← bias, broadcast to b's shape and dtype
    new_bias = jnp.broadcast_to(jnp.asarray(bias, net.bias.dtype), net.bias.shape)
    return eqx.tree_at(lambda m: (m.weight, m.bias), net, (weight, new_bias))


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class AbstractConditioner(eqx.Module):
    """Protocol for `(h, z) → y` conditioning layers.

    Subclasses implement `__call__(h, z)` with `h ∈ ℝ^C` and `z ∈ ℝ^K`. The
    protocol is duck-typed, so there is no `abstractmethod` enforcement.

    Args:
        num_features: Output channel count `C`, which matches `h.shape[-1]`.
        cond_dim: Context dimension `K`, which matches `z.shape[-1]`.
    """

    num_features: int = eqx.field(static=True)
    cond_dim: int = eqx.field(static=True)

    def __call__(self, h: Array, z: Array, /) -> Array:  # pragma: no cover
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Concat conditioner: y = Linear([h ‖ z])
# ---------------------------------------------------------------------------


class ConcatConditioner(AbstractConditioner):
    """Concatenate `h` and `z`, then apply one `Linear`.

    The layer computes `y = W [h ; z] + b`, with `W ∈ ℝ^(C×(C+K))`. It is the
    cheapest conditioner, but its parameter count grows with `cond_dim`: it has
    `(C + K)·C + C` parameters in all. By default the projection starts as
    `W = [I | 0]` and `b = 0`, so `y = h` for every `z` until training moves it.

    Args:
        proj: Linear projection `ℝ^(C+K) → ℝ^C`.
        num_features: Output channels `C`.
        cond_dim: Context dimension `K`.

    Examples:
        Typical case, with eight features and a four-dimensional context:

        >>> import jax.random as jr, jax.numpy as jnp
        >>> from gauss_flows_maps.conditioning import ConcatConditioner
        >>> layer = ConcatConditioner.init(num_features=8, cond_dim=4, key=jr.key(0))
        >>> y = layer(jnp.ones(8), jnp.ones(4))
        >>> y.shape
        (8,)

        Edge case, a one-dimensional context; the layer starts as the identity:

        >>> thin = ConcatConditioner.init(num_features=3, cond_dim=1, key=jr.key(0))
        >>> thin(jnp.arange(3.0), jnp.ones(1))
        Array([0., 1., 2.], dtype=float32)

        Composition with `vmap` over a batch of pairs `(h, z)`:

        >>> import jax
        >>> jax.vmap(layer)(jnp.ones((5, 8)), jnp.ones((5, 4))).shape
        (5, 8)
    """

    proj: eqx.nn.Linear

    @classmethod
    def init(
        cls,
        num_features: int,
        cond_dim: int,
        *,
        key: PRNGKeyArray,
        init: Literal["identity", "default"] = "identity",
    ) -> ConcatConditioner:
        """Build a `ConcatConditioner` that starts as the identity in `h`.

        With `init="identity"` the projection starts at `W = [I | 0]` and `b = 0`,
        so `y = h` for every `z`; with `init="default"` it keeps the
        `eqx.nn.Linear` default init, a random projection of `[h ; z]`.

        Args:
            num_features: Output channel count `C`.
            cond_dim: Context dimension `K`.
            key: PRNG key for the projection's init.
            init: `"identity"` (default) or `"default"`, see above.

        Returns:
            Initialised `ConcatConditioner`.

        Raises:
            ValueError: If `num_features` or `cond_dim` is non-positive, or if
                `init` is not `"identity"` or `"default"`.
        """
        if num_features <= 0 or cond_dim <= 0:
            raise ValueError(
                "num_features and cond_dim must be positive; got "
                f"num_features={num_features}, cond_dim={cond_dim}."
            )
        if init not in ("identity", "default"):
            raise ValueError(f"init must be 'identity' or 'default'; got {init!r}.")
        proj = eqx.nn.Linear(num_features + cond_dim, num_features, key=key)
        if init == "identity":
            # W = [I | 0]: (C, C + K), the identity on h and zero on z
            eye = jnp.eye(num_features, dtype=proj.weight.dtype)
            zeros = jnp.zeros((num_features, cond_dim), dtype=proj.weight.dtype)
            weight = einx.id("c d, c k -> c (d + k)", eye, zeros)
            # b = 0
            bias = jnp.zeros(num_features, dtype=proj.weight.dtype)
            proj = eqx.tree_at(lambda m: (m.weight, m.bias), proj, (weight, bias))
        return cls(
            num_features=num_features,
            cond_dim=cond_dim,
            proj=proj,
        )

    def __call__(
        self,
        h: Float[Array, " C"],
        z: Float[Array, " K"],
    ) -> Float[Array, " C"]:
        """Concatenate `h` and `z`, then project to `C` features.

        Args:
            h: Inner activation `h ∈ ℝ^C`.
            z: Context vector `z ∈ ℝ^K`.

        Returns:
            The conditioned activation `y ∈ ℝ^C`.

        Raises:
            ValueError: If `h` or `z` does not match `num_features` or `cond_dim`.
        """
        if h.shape[-1] != self.num_features:
            raise ValueError(
                f"h.shape[-1]={h.shape[-1]} does not match "
                f"num_features={self.num_features}."
            )
        if z.shape[-1] != self.cond_dim:
            raise ValueError(
                f"z.shape[-1]={z.shape[-1]} does not match cond_dim={self.cond_dim}."
            )
        # [h ; z]
        cat = einx.id("c, k -> (c + k)", h, z)
        # y = W [h ; z] + b
        return self.proj(cat)


# ---------------------------------------------------------------------------
# Affine modulation (FiLM): y = γ(z) ⊙ h + β(z)
# ---------------------------------------------------------------------------


class AffineModulation(AbstractConditioner):
    """Feature-wise linear modulation (FiLM): `y = γ(z) ⊙ h + β(z)`.

    A single `eqx.nn.Linear` maps `z` to `2C` numbers, which split into the shift
    `β` and a raw scale `raw_γ`. The scale `γ` then passes through the chosen
    activation:

    - `"one_plus_tanh"` (default): `γ = 1 + tanh(raw_γ)`.
    - `"exp"`: `γ = exp(raw_γ)`. It is strictly positive, which bijection use
      needs. `log_det` is then `Σ raw_γ`.
    - `"softplus"`: `γ = softplus(raw_γ)`. It is strictly positive and leaves the
      prior more slowly than `"exp"`.
    - `"identity"`: `γ = raw_γ`. It has no positivity guarantee and is rarely
      useful.

    The layer starts as the identity in `h` for every `z`: the generator's weight
    starts at `readout_scale · W` (zero by default) and its bias at `(0, r₀)`, with
    `r₀ = σ⁻¹(1)` the raw scale at which the activation `σ` gives `γ = 1`:

        gamma_activation   γ = σ(r)          r₀
        "one_plus_tanh"    1 + tanh r        0
        "exp"              eʳ                0
        "softplus"         log(1 + eʳ)       log(e − 1) ≈ 0.5413
        "identity"         r                 1

    With a zero weight, `β = 0` and `γ = 1` whatever the code, so `y = h` (the
    adaLN-Zero rule of Peebles and Xie, 2023).

    Args:
        generator: Linear `ℝ^K → ℝ^(2C)` that emits `(β, raw_γ)`.
        num_features: Output channels `C`.
        cond_dim: Context dimension `K`.
        gamma_activation: Parameterisation of `γ`, see the list above.

    References:
        Perez, E., et al. (2018). FiLM: Visual reasoning with a general
        conditioning layer. AAAI.
        Peebles, W. and Xie, S. (2023). Scalable diffusion models with
        transformers. ICCV.

    Examples:
        Typical case, with eight features and a four-dimensional context:

        >>> import jax.random as jr, jax.numpy as jnp
        >>> from gauss_flows_maps.conditioning import AffineModulation
        >>> film = AffineModulation.init(num_features=8, cond_dim=4, key=jr.key(0))
        >>> y = film(jnp.ones(8), jnp.ones(4))
        >>> y.shape
        (8,)

        Edge case, the `"softplus"` scale, which starts at `γ = 1` for any code:

        >>> pos = AffineModulation.init(
        ...     num_features=3, cond_dim=2, key=jr.key(0), gamma_activation="softplus"
        ... )
        >>> pos(jnp.arange(3.0), jnp.array([4.0, -2.0]))
        Array([0., 1., 2.], dtype=float32)

        Composition with `vmap` over a batch of pairs `(h, z)`:

        >>> import jax
        >>> jax.vmap(film)(jnp.ones((5, 8)), jnp.ones((5, 4))).shape
        (5, 8)
    """

    generator: eqx.nn.Linear
    gamma_activation: GammaActivation = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        num_features: int,
        cond_dim: int,
        *,
        key: PRNGKeyArray,
        gamma_activation: GammaActivation = "one_plus_tanh",
        readout_scale: float = 0.0,
    ) -> AffineModulation:
        """Build `AffineModulation` that starts as the identity in `h`.

        The generator's weight starts at `readout_scale` times the `eqx.nn.Linear`
        default and its bias at `(0, r₀)`, with `r₀ = σ⁻¹(1)` (see the class
        docstring), so `β = 0` and `γ = 1` for every code when `readout_scale = 0`.

        Args:
            num_features: Output channel count `C`.
            cond_dim: Context dimension `K`.
            key: PRNG key for the generator's init.
            gamma_activation: Parameterisation of `γ`, see the class docstring.
            readout_scale: Factor on the generator's default weight. The default
                `0` makes the layer exactly the identity for every code; a small
                value such as `1e-2` starts it near the identity with a non-zero
                gradient to the code.

        Returns:
            Initialised `AffineModulation`.

        Raises:
            ValueError: If `num_features` or `cond_dim` is non-positive, or if
                `gamma_activation` is not a recognised value.
        """
        if num_features <= 0 or cond_dim <= 0:
            raise ValueError(
                "num_features and cond_dim must be positive; got "
                f"num_features={num_features}, cond_dim={cond_dim}."
            )
        if gamma_activation not in _GAMMA_ACTIVATIONS:
            raise ValueError(
                f"gamma_activation must be one of {_GAMMA_ACTIVATIONS}; "
                f"got {gamma_activation!r}."
            )
        generator = eqx.nn.Linear(cond_dim, 2 * num_features, key=key)
        # b = (0, r₀): β = 0 and γ = σ(r₀) = 1
        raw_identity = _GAMMA_IDENTITY_RAW[gamma_activation]
        bias = einx.id(
            "beta, gamma -> (beta + gamma)",
            jnp.zeros(num_features),
            jnp.full(num_features, raw_identity),
        )
        # W ← readout_scale · W, so with 0 the code does not reach (β, raw_γ)
        generator = zero_readout(generator, bias=bias, scale=readout_scale)
        return cls(
            num_features=num_features,
            cond_dim=cond_dim,
            generator=generator,
            gamma_activation=gamma_activation,
        )

    def _gamma_beta(self, z: Float[Array, " K"]) -> tuple[Array, Array, Array]:
        """Compute `(raw_γ, γ, β)` from one context vector `z`."""
        # raw = W z + b, with the (β, raw_γ) halves concatenated
        raw = self.generator(z)
        # einx.id keeps the two-way split explicit and avoids jnp.split
        split = einx.id("(two c) -> two c", raw, two=2)
        beta, raw_gamma = split[0], split[1]
        # γ = act(raw_γ)
        gamma = _apply_gamma(raw_gamma, self.gamma_activation)
        return raw_gamma, gamma, beta

    def __call__(
        self,
        h: Float[Array, " C"],
        z: Float[Array, " K"],
    ) -> Float[Array, " C"]:
        """Scale and shift `h` by the scale and shift generated from `z`.

        Args:
            h: Inner activation `h ∈ ℝ^C`.
            z: Context vector `z ∈ ℝ^K`.

        Returns:
            The modulated activation `y ∈ ℝ^C`.

        Raises:
            ValueError: If `h` or `z` does not match `num_features` or `cond_dim`.
        """
        if h.shape[-1] != self.num_features:
            raise ValueError(
                f"h.shape[-1]={h.shape[-1]} does not match "
                f"num_features={self.num_features}."
            )
        if z.shape[-1] != self.cond_dim:
            raise ValueError(
                f"z.shape[-1]={z.shape[-1]} does not match cond_dim={self.cond_dim}."
            )
        _raw_gamma, gamma, beta = self._gamma_beta(z)
        # y = γ ⊙ h + β
        return gamma * h + beta

    def log_det(self, z: Float[Array, " K"]) -> Float[Array, ""]:
        """Sum of `log γ` across the feature axis.

        Only valid when `gamma_activation="exp"`, the one parameterisation for which
        `log γ = raw_γ` exactly. For other modes this raises
        `NotImplementedError`; callers that need a generic Jacobian must compute it
        by hand.

        Args:
            z: Context vector `z ∈ ℝ^K`.

        Returns:
            Scalar log-determinant `Σ log γ` of the diagonal scaling.

        Raises:
            NotImplementedError: If `gamma_activation != "exp"`.

        Examples:
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> film = AffineModulation.init(
            ...     num_features=4, cond_dim=2, key=jr.PRNGKey(0),
            ...     gamma_activation="exp",
            ... )
            >>> film.log_det(jnp.zeros(2)).shape  # scalar Σ log γ = Σ raw_γ
            ()
        """
        if self.gamma_activation != "exp":
            raise NotImplementedError(
                "log_det is only defined for gamma_activation='exp'; got "
                f"{self.gamma_activation!r}. Use exp parameterisation for "
                "bijection wrappers."
            )
        raw_gamma, _gamma, _beta = self._gamma_beta(z)
        # log det = Σ raw_γ, since log γ = raw_γ for the exp activation
        return einx.sum("[c]", raw_gamma)


# ---------------------------------------------------------------------------
# Hypernetwork: (W, b) = g(z); y = W x + b
# ---------------------------------------------------------------------------


class HyperLinear(AbstractConditioner):
    """Generate a target `Linear`'s `(W, b)` from `z`, then apply it.

    A single `eqx.nn.Linear` of output size `C_out·C_in + C_out` produces the flat
    parameter vector of an ad-hoc linear layer. The forward pass consumes single
    examples `x ∈ ℝ^(C_in)` and `z ∈ ℝ^K` and returns `ℝ^(C_out)`.

    The generator `G ∈ ℝ^((C_out·C_in + C_out)×K)` starts so that the generated
    weights have the variance of the target layer's own initialisation, times
    `init_scale²` (hyperfan initialisation, Chang, Flokas and Lipson, 2020). If the
    entries of `G` are independent with mean zero and variance `v_G`, and the code's
    entries have second moment `m₂ = 𝔼[z_k²]`, each generated weight has variance
    `Var[W_ij] = K v_G m₂`. To start at the target variance `v* = σ*²` the
    generator draws

        G_ij ~ 𝒩(0, v_G),    v_G = s² v* / (K m₂),

    with `s` the `init_scale`, `σ*` the `target_std` and `m₂` the
    `cond_second_moment` of `HyperLinear.init`. The rows of `G` that generate `b`,
    and the generator's own bias, start at zero, so the generated `b` is zero for
    every code at init.

    Algorithm:
        1. Generate the flat parameters `θ = g(z)` from the generator `g`.
        2. Split `θ` into `W ∈ ℝ^(C_out×C_in)`, filled row by row, and `b ∈ ℝ^(C_out)`.
        3. Apply the generated map `y = W x + b`.

    Args:
        generator: Linear `ℝ^K → ℝ^(C_out·C_in + C_out)`.
        target_in: Input dimension `C_in` of the generated `Linear`.
        target_out: Output dimension `C_out` of the generated `Linear`, which is
            `num_features`.
        cond_dim: Context dimension `K`.
        num_features: Alias for `target_out`, which satisfies the protocol.

    References:
        Pan, Brunton and Kutz (2023). Neural implicit flow. JMLR.
        Chang, O., Flokas, L. and Lipson, H. (2020). Principled weight
        initialization for hypernetworks. ICLR.

    Examples:
        Typical case, mapping four inputs to eight outputs:

        >>> import jax.random as jr, jax.numpy as jnp
        >>> from gauss_flows_maps.conditioning import HyperLinear
        >>> hyper = HyperLinear.init(
        ...     target_in=4, target_out=8, cond_dim=3, key=jr.key(0)
        ... )
        >>> y = hyper(jnp.ones(4), jnp.ones(3))
        >>> y.shape
        (8,)

        Edge case, a one-dimensional target:

        >>> scalar = HyperLinear.init(
        ...     target_in=1, target_out=1, cond_dim=1, key=jr.key(0)
        ... )
        >>> scalar(jnp.ones(1), jnp.ones(1)).shape
        (1,)

        Composition with `vmap` over a batch of pairs `(x, z)`:

        >>> import jax
        >>> jax.vmap(hyper)(jnp.ones((5, 4)), jnp.ones((5, 3))).shape
        (5, 8)
    """

    generator: eqx.nn.Linear
    target_in: int = eqx.field(static=True)
    target_out: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        target_in: int,
        target_out: int,
        cond_dim: int,
        *,
        key: PRNGKeyArray,
        target_std: float | None = None,
        cond_second_moment: float = 1.0,
        init_scale: float = 1.0,
    ) -> HyperLinear:
        """Build a `HyperLinear` whose generated layer starts at a target variance.

        The generator's weights draw `G_ij ~ 𝒩(0, s² σ*² / (K m₂))` for the rows
        that generate `W`; the rows that generate `b` and the generator's bias
        start at zero. Averaged over codes with `𝔼[z_k²] = m₂`, the generated
        weights then have standard deviation `s σ*`.

        Args:
            target_in: Input dimension `C_in` of the generated `Linear`.
            target_out: Output dimension `C_out` of the generated `Linear`.
            cond_dim: Context dimension `K`.
            key: PRNG key for the generator's init.
            target_std: Standard deviation `σ*` of the target layer's own initial
                weights. The default `1/√(3 C_in)` is that of `eqx.nn.Linear`,
                whose weights draw `U(−1/√C_in, 1/√C_in)`.
            cond_second_moment: Second moment `m₂ = 𝔼[z_k²]` of the code's
                entries. The default `1` holds for a standardised code or an
                embedding that ends in a layer norm.
            init_scale: Factor `s` on the generated weights' standard deviation;
                with `1` the generated layer starts at the target's variance.

        Returns:
            Initialised `HyperLinear`.

        Raises:
            ValueError: If `target_in`, `target_out`, `cond_dim`, `target_std`,
                `cond_second_moment` or `init_scale` is non-positive.
        """
        if target_in <= 0 or target_out <= 0 or cond_dim <= 0:
            raise ValueError(
                "target_in, target_out, and cond_dim must all be positive; got "
                f"target_in={target_in}, target_out={target_out}, "
                f"cond_dim={cond_dim}."
            )
        if init_scale <= 0:
            raise ValueError(f"init_scale must be > 0; got {init_scale}.")
        if cond_second_moment <= 0:
            raise ValueError(
                f"cond_second_moment must be > 0; got {cond_second_moment}."
            )
        if target_std is None:
            # eqx.nn.Linear draws U(−1/√C_in, 1/√C_in), whose std is 1/√(3 C_in)
            target_std = 1.0 / math.sqrt(3.0 * target_in)
        if target_std <= 0:
            raise ValueError(f"target_std must be > 0; got {target_std}.")
        w_size = target_out * target_in
        flat_size = w_size + target_out
        gen = eqx.nn.Linear(cond_dim, flat_size, key=key)
        # σ_G = s σ* / √(K m₂), so that Var[W_ij] = K σ_G² m₂ = s² σ*²
        generator_std = (
            init_scale * target_std / math.sqrt(cond_dim * cond_second_moment)
        )
        # G_W: (C_out·C_in, K), entries ~ 𝒩(0, σ_G²)
        weight_rows = generator_std * jr.normal(
            key, (w_size, cond_dim), dtype=gen.weight.dtype
        )
        # G_b: (C_out, K) = 0, so the generated bias is zero for every code
        bias_rows = jnp.zeros((target_out, cond_dim), dtype=gen.weight.dtype)
        gen = eqx.tree_at(
            lambda m: m.weight,
            gen,
            jnp.concatenate([weight_rows, bias_rows], axis=0),
        )
        gen = eqx.tree_at(
            lambda m: m.bias,
            gen,
            jnp.zeros_like(gen.bias),
        )
        return cls(
            num_features=target_out,
            cond_dim=cond_dim,
            generator=gen,
            target_in=target_in,
            target_out=target_out,
        )

    def _split_params(self, flat: Array) -> tuple[Array, Array]:
        """Split the flat vector into `W ∈ ℝ^(C_out×C_in)` and `b ∈ ℝ^(C_out)`."""
        w_size = self.target_out * self.target_in
        flat_W, flat_b = flat[:w_size], flat[w_size:]
        # W = reshape(flat_W, (C_out, C_in))
        W = einx.id(
            "(c c_in) -> c c_in", flat_W, c=self.target_out, c_in=self.target_in
        )
        return W, flat_b

    def __call__(
        self,
        x: Float[Array, " C_in"],
        z: Float[Array, " K"],
    ) -> Float[Array, " C_out"]:
        """Generate `(W, b)` from `z` and apply them to `x`.

        Args:
            x: Input vector `x ∈ ℝ^(C_in)`.
            z: Context vector `z ∈ ℝ^K`.

        Returns:
            The output `y ∈ ℝ^(C_out)`.

        Raises:
            ValueError: If `x` or `z` does not match `target_in` or `cond_dim`.
        """
        if x.shape[-1] != self.target_in:
            raise ValueError(
                f"x.shape[-1]={x.shape[-1]} does not match target_in={self.target_in}."
            )
        if z.shape[-1] != self.cond_dim:
            raise ValueError(
                f"z.shape[-1]={z.shape[-1]} does not match cond_dim={self.cond_dim}."
            )
        # θ = g(z)
        flat = self.generator(z)
        W, b = self._split_params(flat)
        # y = W x + b
        return W @ x + b


__all__ = [
    "_GAMMA_ACTIVATIONS",
    "AbstractConditioner",
    "AffineModulation",
    "ConcatConditioner",
    "GammaActivation",
    "HyperLinear",
    "zero_readout",
]
