# Conditioners

A conditioner is a layer $(\vect{h}, \vect{c}) \mapsto \vect{y}$ that transforms an inner activation $\vect{h} \in \mathbb{R}^{C}$ with a context or latent code $\vect{c} \in \mathbb{R}^{K}$, passed as the second positional argument, `layer(h, c)`. It is the same mechanism in a conditional flow and in a conditioned neural field, so `gauss_flows_maps.conditioning` holds it once for both. Each acts on one example and composes with `jax.vmap` over a batch of pairs $(\vect{h}, \vect{c})$.

- `ConcatConditioner` concatenates and projects, $\vect{y} = \mat{W} [\vect{h}; \vect{c}] + \vect{b}$. It is the cheapest, but its parameter count grows with $K$.
- `AffineModulation` (FiLM) scales and shifts, $\vect{y} = \gvect{\gamma}(\vect{c}) \odot \vect{h} + \gvect{\beta}(\vect{c})$, with $[\gvect{\beta}; \vect{r}_\gamma] = \mat{W}\varphi(\vect{c}) + \vect{b}$ and $\gvect{\gamma} = \sigma(\vect{r}_\gamma)$ for its scale map $\sigma$ (`gamma_activation`), where $\varphi$ is an optional MLP trunk (`trunk_width`, `trunk_depth`, `trunk_activation`; the identity without one). `modulation(c)` returns $(\gvect{\gamma}, \log \gvect{\gamma}, \gvect{\beta})$, and `log_det(c)` returns $\log \lvert \det \partial \vect{y} / \partial \vect{h} \rvert = \sum_{i=1}^{C} \log \gamma_i$ for every positive map, from the map's stable `log_value`.
- `HyperLinear` generates the weights of a target linear layer from the code, $(\mathrm{vec}\mat{W}_t, \vect{b}_t) = g(\vect{c})$, and applies $\vect{y} = \mat{W}_t \vect{x} + \vect{b}_t$.

`ConcatConditioner` and `AffineModulation` start as the identity in $\vect{h}$ for every code, so a conditional layer starts as its unconditional layer and the step-0 likelihood is the base model's. `ConcatConditioner` starts at $\mat{W} = [\mat{I} \mid \mat{0}]$ and $\vect{b} = \vect{0}$ (pass `init="default"` for the `eqx.nn.Linear` draw). `AffineModulation` starts its generator's weight at `readout_scale` times its default draw (zero by default) and its bias at $(\vect{0}, r_0 \vect{1})$, where $r_0 = \sigma^{-1}(1)$ is the raw scale at which the scale map gives $\gamma = 1$; with a zero weight the generator ignores the code, so $\gvect{\beta} = \vect{0}$ and $\gvect{\gamma} = \vect{1}$ (the adaLN-Zero rule of Peebles and Xie, 2023). The weight still learns from the first step, and a small `readout_scale` such as $10^{-2}$ also keeps a gradient to the code at step 0. `zero_readout` gives the same start to any `eqx.nn.Linear` or to the last layer of an `eqx.nn.MLP`.

The scale map is a `Reparametrised` or `Composed` map of [`gauss_flows_maps.reparam`](reparam.md), or one of these shorthands:

| `gamma_activation` | Map | $\gamma = \sigma(r)$ | $r_0$ |
| --- | --- | --- | --- |
| `"one_plus_tanh"` (default) | `Reparametrised("sigmoid", lower=0, upper=2)` | $2 / (1 + e^{-r})$ | $0$ |
| `"exp"` | `Reparametrised("exp")` | $e^{r}$ | $0$ |
| `"softplus"` | `Reparametrised("softplus")` | $\log(1 + e^{r})$ | $\log(e - 1) \approx 0.5413$ |
| `"identity"` | none | $r$ | $1$ |

Because $1 + \tanh r = 2 / (1 + e^{-2r})$, `"one_plus_tanh"` is the sigmoid map on $(0, 2)$ of $r$ itself: it agrees with $1 + \tanh r$ at $r = 0$ and differs elsewhere. `"identity"` has no positive scale, so its `log_det` raises. A log-scale bounded by $B$ keeps $\gamma$ inside $(e^{-B}, e^{B})$:

```python
from gauss_flows_maps.reparam import Composed, Reparametrised

# γ = exp(−B + 2B σ(r)) = exp(B tanh(r/2)), with B = 3
bounded = Composed(
    outer=Reparametrised("exp"),
    inner=Reparametrised("sigmoid", lower=-3.0, upper=3.0),
)
film = AffineModulation.init(16, 7, key=key, gamma_activation=bounded, trunk_width=64, trunk_depth=2)
```

`HyperLinear` generates $\vect{\theta} = (\mathrm{vec}\mat{W}_t, \vect{b}_t) = \mat{G}\vect{c}$ with a generator $\mat{G} \in \mathbb{R}^{(C_\text{out} C_\text{in} + C_\text{out}) \times K}$. If the entries of $\mat{G}$ are independent with mean zero and variance $v_G$, and the code's entries have second moment $m_2 = \mathbb{E}[c_k^2]$, each generated weight has variance $K v_G m_2$. To start the generated layer at the variance $v^\star = \sigma_\star^2$ of the target layer's own initialisation, times $s^2$, the generator's weights draw from $\mathcal{N}(0, v_G)$ with

$$
v_G = \frac{s^2 v^\star}{K m_2},
$$

where $s$ is `init_scale` (default 1), $\sigma_\star$ is `target_std` (default $1/\sqrt{3 C_\text{in}}$, the standard deviation of `eqx.nn.Linear`'s own initial weights) and $m_2$ is `cond_second_moment` (default 1, which holds for a standardised code or an embedding that ends in a layer norm). This is hyperfan initialisation (Chang, Flokas and Lipson, 2020): the generator's variance comes from the variance the generated weights need, not from the generator's own fan-in. The rows of $\mat{G}$ that generate $\vect{b}_t$, and the generator's bias, start at zero, so the generated bias is zero at init.

The trainable linear maps keep the field names `proj` (in `ConcatConditioner`) and `generator` (in `AffineModulation` and `HyperLinear`), because pyrox-nn's Bayesian conditioners swap their `weight` and `bias` by name.

::: gauss_flows_maps.conditioning.AbstractConditioner

::: gauss_flows_maps.conditioning.ConcatConditioner

::: gauss_flows_maps.conditioning.AffineModulation

::: gauss_flows_maps.conditioning.HyperLinear

::: gauss_flows_maps.conditioning.zero_readout
