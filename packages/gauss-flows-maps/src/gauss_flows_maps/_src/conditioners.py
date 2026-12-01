"""Conditioning layers `c(h, z) → y` that transform an inner activation `h`.

Each layer draws on a context or latent code `z`. The concrete conditioners are
`ConcatConditioner`, `AffineModulation` and `HyperLinear`, moved unchanged from
geonnax (`geonnax/_src/conditioning/_conditioners.py` at `91efd7c`).
"""

from __future__ import annotations

import math
from typing import Literal

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray


GammaActivation = Literal["one_plus_tanh", "exp", "softplus", "identity"]


_GAMMA_ACTIVATIONS: tuple[str, ...] = ("one_plus_tanh", "exp", "softplus", "identity")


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
    `(C + K)·C + C` parameters in all. The projection uses the `eqx.nn.Linear`
    default init.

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

        Edge case, a one-dimensional context:

        >>> thin = ConcatConditioner.init(num_features=3, cond_dim=1, key=jr.key(0))
        >>> thin(jnp.ones(3), jnp.ones(1)).shape
        (3,)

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
    ) -> ConcatConditioner:
        """Build a `ConcatConditioner` with the default `eqx.nn.Linear` init.

        Args:
            num_features: Output channel count `C`.
            cond_dim: Context dimension `K`.
            key: PRNG key for the projection's init.

        Returns:
            Initialised `ConcatConditioner`.

        Raises:
            ValueError: If `num_features` or `cond_dim` is non-positive.
        """
        if num_features <= 0 or cond_dim <= 0:
            raise ValueError(
                "num_features and cond_dim must be positive; got "
                f"num_features={num_features}, cond_dim={cond_dim}."
            )
        proj = eqx.nn.Linear(num_features + cond_dim, num_features, key=key)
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

    - `"one_plus_tanh"` (default): `γ = 1 + tanh(raw_γ)`. The generator's bias is
      zero at init, so the layer is the identity until training moves it.
    - `"exp"`: `γ = exp(raw_γ)`. It is strictly positive, which bijection use
      needs. `log_det` is then `Σ raw_γ`.
    - `"softplus"`: `γ = softplus(raw_γ)`. It is strictly positive and leaves the
      prior more slowly than `"exp"`.
    - `"identity"`: `γ = raw_γ`. It has no positivity guarantee and is rarely
      useful.

    Args:
        generator: Linear `ℝ^K → ℝ^(2C)` that emits `(β, raw_γ)`.
        num_features: Output channels `C`.
        cond_dim: Context dimension `K`.
        gamma_activation: Parameterisation of `γ`, see the list above.

    References:
        Perez, E., et al. (2018). FiLM: Visual reasoning with a general
        conditioning layer. AAAI.

    Examples:
        Typical case, with eight features and a four-dimensional context:

        >>> import jax.random as jr, jax.numpy as jnp
        >>> from gauss_flows_maps.conditioning import AffineModulation
        >>> film = AffineModulation.init(num_features=8, cond_dim=4, key=jr.key(0))
        >>> y = film(jnp.ones(8), jnp.ones(4))
        >>> y.shape
        (8,)

        Edge case, the strictly positive `"exp"` scale, with a zero context the
        layer returns `β` plus the scaled input:

        >>> pos = AffineModulation.init(
        ...     num_features=3, cond_dim=2, key=jr.key(0), gamma_activation="exp"
        ... )
        >>> pos(jnp.ones(3), jnp.zeros(2)).shape
        (3,)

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
    ) -> AffineModulation:
        """Build `AffineModulation` with the default two-output `Linear` generator.

        Args:
            num_features: Output channel count `C`.
            cond_dim: Context dimension `K`.
            key: PRNG key for the generator's init.
            gamma_activation: Parameterisation of `γ`, see the class docstring.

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
        assert generator.bias is not None
        # a zero bias gives γ = 1 and β = 0 at init, the identity (Perez et al., 2018)
        generator = eqx.tree_at(
            lambda m: m.bias,
            generator,
            jnp.zeros_like(generator.bias),
        )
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
]
