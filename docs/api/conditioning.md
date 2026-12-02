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

## Conditioning in gauss_flows

Every conditional layer of gauss_flows reads its condition $\vect{c} \in \mathbb{R}^{K}$ through a conditioner of this module and starts as its unconditional self, so the step-0 likelihood of a conditional flow is that of the same flow without the condition. $K$ is the layer's `cond_dim` (`control_dim` for `ContinuousAffineCoupling`), and $\vect{x}_p$ below is the passive half of a coupling's input, the coordinates it leaves untouched.

| Layer | Conditioner | Input | Starts as |
| --- | --- | --- | --- |
| [`Conditioner`](bijections.md#conditional-wrappers) | `AffineModulation` | $\vect{c}$ | its inner bijection $f$ |
| [`ConditionalDiagGaussian`](distributions.md#euclidean-bases) | `AffineModulation` | $\vect{c}$ | $\mathcal{N}(\vect{0}, \mat{I})$ |
| [`GINCoupling`, `ContinuousAffineCoupling`](bijections.md#coupling-layers) | `AffineModulation` | $[\vect{x}_p; \vect{c}]$ | the identity |
| [the FlowJax-built couplings](bijections.md#coupling-layers) | FlowJax's MLP, through `zero_readout` | $[\vect{x}_p; \vect{c}]$ | the transformer's initial value |

The FlowJax-built couplings are `AffineCoupling`, `RQSplineCoupling`, `CircularRQSplineCoupling`, `MixtureGaussianCDFCoupling` and `DeepSigmoidCoupling`. The couplings read $\vect{c}$ only when they are built with a `cond_dim` (or a `control_dim`); without one their input is $\vect{x}_p$ alone. No layer of gauss_flows uses `ConcatConditioner` or `HyperLinear`; they are here for conditioned neural fields and for layers outside the package.

**The modulation.** The first four layers share one head. For an input $\vect{u} \in \mathbb{R}^{M}$ (the condition, or the passive half joined to it) and $C$ modulated features, an `AffineModulation` reads a raw shift and a raw scale from its trunk $\varphi$ ($\mathbb{R}^{M} \to \mathbb{R}^{H}$, `nn_depth` layers of width `nn_width` with `activation`, or the identity with $H = M$ when `nn_depth=0`) and its readout $\mat{W} \in \mathbb{R}^{2C \times H}$, $\vect{b} \in \mathbb{R}^{2C}$:

$$
[\vect{r}_\beta; \vect{r}_\gamma] = \mat{W}\varphi(\vect{u}) + \vect{b}.
$$

The shift is $\gvect{\beta} = \vect{r}_\beta$ and the scale is $\gvect{\gamma} = \sigma(\vect{r}_\gamma)$, where $\sigma$ is the positive scale map, applied elementwise. They modulate the activation $\vect{h} \in \mathbb{R}^{C}$ as

$$
\vect{y} = \gvect{\gamma} \odot \vect{h} + \gvect{\beta}.
$$ The map is elementwise in $\vect{h}$, so its log-Jacobian is the sum of the scale map's log-values,

$$
\log \lvert \det \partial \vect{y} / \partial \vect{h} \rvert = \sum_{i=1}^{C} \log \sigma(r_{\gamma,i}),
$$

which each map computes in a stable closed form (its `log_value`) rather than as the logarithm of $\gamma_i$. Each layer uses the head in its own way. `Conditioner` modulates $\vect{h} = f(\vect{x})$ and adds the log-Jacobian of $f$. `ConditionalDiagGaussian` draws $\vect{x} = \gvect{\beta} + \gvect{\gamma} \odot \gvect{\epsilon}$, so its log-density is $\log \mathcal{N}(\gvect{\epsilon}; \vect{0}, \mat{I}) - \sum_{i} \log \sigma(r_{\gamma,i})$ at $\gvect{\epsilon} = (\vect{x} - \gvect{\beta}) / \gvect{\gamma}$. `ContinuousAffineCoupling` multiplies $\log \gvect{\gamma}$ and $\gvect{\beta}$ by its time gate $g(t)$, so its log-Jacobian is $g(t) \sum_{i} \log \sigma(r_{\gamma,i})$. `GINCoupling` subtracts the mean of $\log \gvect{\gamma}$ before it scales, so it preserves volume and its log-Jacobian is zero.

**Identity at init and `readout_scale`.** The four layers take `readout_scale` (default $0$) and start the readout at $\mat{W} = s \mat{W}_0$, where $s$ is `readout_scale` and $\mat{W}_0$ the readout's default draw, and $\vect{b} = (\vect{0}, r_0 \vect{1})$ with $r_0 = \sigma^{-1}(1)$. With the default $s = 0$ the readout ignores its input, so $\vect{r}_\beta = \vect{0}$ and $\vect{r}_\gamma = r_0 \vect{1}$ for every $\vect{u}$, which gives $\gvect{\beta} = \vect{0}$, $\gvect{\gamma} = \vect{1}$ and a zero log-Jacobian: `Conditioner` is exactly $f$, `ConditionalDiagGaussian` is exactly $\mathcal{N}(\vect{0}, \mat{I})$, and the two couplings are exactly the identity, for every condition. The readout's weight still learns from the first step. A small `readout_scale` such as $10^{-2}$ starts the layer close to that point rather than at it, and it also gives the trunk and the condition a gradient at step 0. A pre-built `modulation` replaces the arguments from `nn_width` to `scale_map` and keeps its own initialisation. The couplings built on FlowJax's `Coupling` take no `readout_scale`: `zero_readout` always zeroes the last layer of their MLP, and FlowJax adds the MLP's output to the transformer's initial parameters, so each starts at its transformer's initial value for every input, which is the identity for all of them except `DeepSigmoidCoupling` (a fixed sum of sigmoids).

**Scale maps.** `scale_map` takes any positive map of [`gauss_flows_maps.reparam`](reparam.md) or one of the shorthands `"exp"`, `"softplus"` and `"one_plus_tanh"` in the table above. `"identity"` raises a `ValueError`, because a flow layer needs its log-Jacobian. The flow layers default to `"exp"` (with $r_0 = 0$), whereas `AffineModulation.init` on its own defaults to `"one_plus_tanh"`. The bounded log-scale above, $\gamma_i = \exp(B \tanh(r_{\gamma,i} / 2))$, keeps $\lvert \log \gamma_i \rvert < B$ for every input (the soft clamp that many affine coupling flows put on their log-scales) and also has $r_0 = 0$:

```python
import jax.random as jr
from gauss_flows_maps.bijections import GINCoupling
from gauss_flows_maps.reparam import Composed, Reparametrised

# log γ bounded by 3, on the passive half of x joined to a code c of size 3
bounded = Composed(
    outer=Reparametrised("exp"),
    inner=Reparametrised("sigmoid", lower=-3.0, upper=3.0),
)
coupling = GINCoupling(jr.key(0), shape=(4,), cond_dim=3, readout_scale=1e-2, scale_map=bounded)
```

[Notebook 08](../08-conditional-flow-three-ways/) conditions a two-moons flow three ways (the base, the couplings, or both) and shows what each can model.

## Reference

::: gauss_flows_maps.conditioning.AbstractConditioner

::: gauss_flows_maps.conditioning.ConcatConditioner

::: gauss_flows_maps.conditioning.AffineModulation

::: gauss_flows_maps.conditioning.HyperLinear

::: gauss_flows_maps.conditioning.zero_readout
