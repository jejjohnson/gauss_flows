# Conditioners

A conditioner is a layer $c(\vect{h}, \vect{z}) \to \vect{y}$ that transforms an inner activation $\vect{h} \in \mathbb{R}^{C}$ with a context or latent code $\vect{z} \in \mathbb{R}^{K}$. It is the same mechanism in a conditional flow and in a conditioned neural field, so `gauss_flows_maps.conditioning` holds it once for both. Each acts on one example and composes with `jax.vmap` over a batch of pairs $(\vect{h}, \vect{z})$.

- `ConcatConditioner` concatenates and projects, $\vect{y} = \mat{W} [\vect{h}; \vect{z}] + \vect{b}$. It is the cheapest, but its parameter count grows with $K$.
- `AffineModulation` (FiLM) scales and shifts, $\vect{y} = \gvect{\gamma}(\vect{z}) \odot \vect{h} + \gvect{\beta}(\vect{z})$, with $[\gvect{\beta}; \vect{r}_\gamma] = \mat{W}\vect{z} + \vect{b}$ and $\gvect{\gamma} = \sigma(\vect{r}_\gamma)$ for its `gamma_activation` $\sigma$. With `gamma_activation="exp"` the scale is strictly positive and `log_det` returns $\sum_c r_{\gamma,c}$.
- `HyperLinear` generates the weights of a target linear layer from the code, $(\mathrm{vec}\mat{W}_t, \vect{b}_t) = g(\vect{z})$, and applies $\vect{y} = \mat{W}_t \vect{x} + \vect{b}_t$.

The trainable linear maps keep the field names `proj` (in `ConcatConditioner`) and `generator` (in `AffineModulation` and `HyperLinear`), because pyrox-nn's Bayesian conditioners swap their `weight` and `bias` by name.

::: gauss_flows_maps.conditioning.AbstractConditioner

::: gauss_flows_maps.conditioning.ConcatConditioner

::: gauss_flows_maps.conditioning.AffineModulation

::: gauss_flows_maps.conditioning.HyperLinear
