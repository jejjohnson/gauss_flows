# Conditioners

A conditioner is a layer $c(\vect{h}, \vect{z}) \to \vect{y}$ that transforms an inner activation $\vect{h} \in \mathbb{R}^{C}$ with a context or latent code $\vect{z} \in \mathbb{R}^{K}$. It is the same mechanism in a conditional flow and in a conditioned neural field, so `gauss_flows_maps.conditioning` holds it once for both. Each acts on one example and composes with `jax.vmap` over a batch of pairs $(\vect{h}, \vect{z})$.

- `ConcatConditioner` concatenates and projects, $\vect{y} = \mat{W} [\vect{h}; \vect{z}] + \vect{b}$. It is the cheapest, but its parameter count grows with $K$.
- `AffineModulation` (FiLM) scales and shifts, $\vect{y} = \gvect{\gamma}(\vect{z}) \odot \vect{h} + \gvect{\beta}(\vect{z})$, with $[\gvect{\beta}; \vect{r}_\gamma] = \mat{W}\vect{z} + \vect{b}$ and $\gvect{\gamma} = \sigma(\vect{r}_\gamma)$ for its `gamma_activation` $\sigma$. With `gamma_activation="exp"` the scale is strictly positive and `log_det` returns $\sum_c r_{\gamma,c}$.
- `HyperLinear` generates the weights of a target linear layer from the code, $(\mathrm{vec}\mat{W}_t, \vect{b}_t) = g(\vect{z})$, and applies $\vect{y} = \mat{W}_t \vect{x} + \vect{b}_t$.

`ConcatConditioner` and `AffineModulation` start as the identity in $\vect{h}$ for every code, so a conditional layer starts as its unconditional layer and the step-0 likelihood is the base model's. `ConcatConditioner` starts at $\mat{W} = [\mat{I} \mid \mat{0}]$ and $\vect{b} = \vect{0}$ (pass `init="default"` for the `eqx.nn.Linear` draw). `AffineModulation` starts its generator's weight at `readout_scale` times its default draw (zero by default) and its bias at $(\vect{0}, r_0 \vect{1})$, where $r_0 = \sigma^{-1}(1)$ is the raw scale at which the activation gives $\gamma = 1$; with a zero weight the generator ignores the code, so $\gvect{\beta} = \vect{0}$ and $\gvect{\gamma} = \vect{1}$ (the adaLN-Zero rule of Peebles and Xie, 2023). The weight still learns from the first step, and a small `readout_scale` such as $10^{-2}$ also keeps a gradient to the code at step 0. `zero_readout` gives the same start to any `eqx.nn.Linear` or to the last layer of an `eqx.nn.MLP`.

| `gamma_activation` | $\gamma = \sigma(r)$ | $r_0$ |
| --- | --- | --- |
| `"one_plus_tanh"` | $1 + \tanh r$ | $0$ |
| `"exp"` | $e^{r}$ | $0$ |
| `"softplus"` | $\log(1 + e^{r})$ | $\log(e - 1) \approx 0.5413$ |
| `"identity"` | $r$ | $1$ |

`HyperLinear` generates $\vect{\theta} = (\mathrm{vec}\mat{W}_t, \vect{b}_t) = \mat{G}\vect{z}$ with a generator $\mat{G} \in \mathbb{R}^{(C_\text{out} C_\text{in} + C_\text{out}) \times K}$. If the entries of $\mat{G}$ are independent with mean zero and variance $v_G$, and the code's entries have second moment $m_2 = \mathbb{E}[z_k^2]$, each generated weight has variance $K v_G m_2$. To start the generated layer at the variance $v^\star = \sigma_\star^2$ of the target layer's own initialisation, times $s^2$, the generator's weights draw from $\mathcal{N}(0, v_G)$ with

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
