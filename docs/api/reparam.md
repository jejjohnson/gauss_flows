# Reparametrisations

A constrained parameter (a positive viscosity, a fraction, a covariance factor, mixture weights) is written as $x = g(u)$, with $u$ unconstrained and $g$ a bijection onto the constrained set. A model stores $u$ as its trainable leaf and only ever sees $x$, so no gradient step on $u$ can leave the set. `gauss_flows_maps.reparam` is the stack's one home for these maps, in the Core-layer package that geonnax, sesmax, pyrox and argminax can all import.

Every map is an `AbstractReparametrisation` with `forward` ($u \mapsto x$), `inverse` ($x \mapsto u$), `log_det_jacobian` ($\log |\det J_g(u)|$) and `parameter`, which turns an initial value $x_0$ into a `paramax.Parameterize` leaf that `paramax.unwrap` gives back as $x_0$:

```python
import paramax
from gauss_flows_maps.reparam import Reparametrised

# ν = softplus(u), stored as u = softplus⁻¹(10⁻⁴)
viscosity = Reparametrised("softplus").parameter(1e-4)

# the model sees ν = 10⁻⁴; the optimiser steps u
nu = paramax.unwrap(viscosity)
```

`parameter` checks the value before it inverts it (finite, strictly positive for `softplus` with no lower bound, strictly inside a finite interval for `sigmoid`) and raises `ValueError` otherwise. Two leaves built from equal maps have equal pytree structures, so models built from them stack with `jax.tree.map`.

## Elementwise maps

For an elementwise map the Jacobian is diagonal, so $\log |\det J_g(u)| = \sum_i \log g'(u_i)$. With $a$ the lower bound and $b$ the upper bound:

| Map | $g(u)$ | $\log g'(u)$ | $g^{-1}(x)$ |
| --- | --- | --- | --- |
| `exp` | $a + e^{u}$ | $u$ | $\log(x - a)$ |
| `softplus` | $a + \mathrm{softplus}(u)$ | $-\mathrm{softplus}(-u)$ | $y + \log(-\mathrm{expm1}(-y))$, with $y = x - a$ |
| `sigmoid` | $a + (b - a)\sigma(u)$ | $\log(b - a) - \mathrm{softplus}(u) - \mathrm{softplus}(-u)$ | $\mathrm{logit}((x - a)/(b - a))$ |

For a composition $g_2 \circ g_1$, $\log g'(u) = \log g_2'(g_1(u)) + \log g_1'(u)$ and the inverse is $g_1^{-1} \circ g_2^{-1}$. Since $1 + \tanh u = 2\sigma(2u)$, a `1 + tanh` scale is `sigmoid` on $(0, 2)$, and `Composed(outer=Reparametrised("exp"), inner=Reparametrised("sigmoid", lower=-3.0, upper=3.0))` is the bounded log-scale $\gamma = \exp(3\tanh(u/2))$.

::: gauss_flows_maps.reparam.AbstractReparametrisation

::: gauss_flows_maps.reparam.Reparametrised

::: gauss_flows_maps.reparam.Composed

## Structured maps

`CholeskyFactor` fills the lower triangle of $L$ from $u \in \mathbb{R}^{D(D+1)/2}$ and puts the diagonal through a positive map $h$, so $\log |\det J(u)| = \sum_i \log h'(u_{ii})$. `Simplex` maps $u \in \mathbb{R}^{K-1}$ to $w = \mathrm{softmax}([u, 0])$; on the first $K - 1$ weights its Jacobian is $\mathrm{diag}(w) - w w^\top$, whose determinant is $\prod_{k=1}^{K} w_k$.

::: gauss_flows_maps.reparam.CholeskyFactor

::: gauss_flows_maps.reparam.Simplex
