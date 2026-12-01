# Monotone inverses

`gauss_flows_maps.monotone` inverts an elementwise increasing function $f$ that has no closed-form inverse. For a target $\tau$ and a bracket $[x_{\mathrm{lo}}, x_{\mathrm{hi}}]$ with $f(x_{\mathrm{lo}}) \le \tau \le f(x_{\mathrm{hi}})$, the function $x \mapsto f(x) - \tau$ changes sign once on the bracket, so a bracketing root finder needs neither a derivative nor a starting guess. A mixture CDF, the monotone transformer of a normalizing flow and an ensemble CDF are the usual cases.

[`monotone_inverse`](#gauss_flows_maps.monotone.monotone_inverse) returns $x_\tau = f^{-1}(\tau)$, entry by entry, and is safe under `jax.jit` and `jax.vmap`. Its gradients come from the implicit function theorem through `optimistix.ImplicitAdjoint`: with $f' = \partial f / \partial x$ (the density $p$ when $f$ is a CDF),

$$
\frac{\partial x_\tau}{\partial \theta} = -\frac{\partial_\theta f(x_\tau; \theta)}{f'(x_\tau; \theta)}, \qquad \frac{\partial x_\tau}{\partial \tau} = \frac{1}{f'(x_\tau; \theta)}.
$$

By default it uses [`Chandrupatla`](#gauss_flows_maps.monotone.Chandrupatla), an `optimistix.AbstractRootFinder` that takes an inverse-quadratic-interpolation step when the interpolant is monotone on the bracket and bisects otherwise, so it keeps the guarantee of bisection and converges superlinearly near a smooth root. Any optimistix root finder that takes `options=dict(lower=..., upper=...)` can replace it.

## Worked example: quantiles of a Gaussian mixture

The two-component mixture $F(y) = \frac{1}{2} \Phi(y + 1) + \frac{1}{2} \Phi((y - 2) / 0.5)$ has no closed-form quantile function. Its 5 %, 50 % and 95 % quantiles, bracketed in $[-10, 10]$:

```python
import jax.numpy as jnp
import jax.scipy.stats as jss
from gauss_flows_maps.monotone import monotone_inverse


def mixture_cdf(y):
    return 0.5 * jss.norm.cdf(y + 1.0) + 0.5 * jss.norm.cdf((y - 2.0) / 0.5)


levels = jnp.array([0.05, 0.5, 0.95])
quantiles = monotone_inverse(mixture_cdf, levels, -10.0, 10.0, rtol=1e-6)
print([round(float(v), 4) for v in quantiles])
# [-2.2816, 1.0, 2.6412]
```

The median is exactly 1, where $\Phi(2)$ and $\Phi(-2)$ sum to one. A level outside $[F(y_{\mathrm{lo}}), F(y_{\mathrm{hi}})]$ returns the nearer endpoint, or raises with `throw=True`.

## Reference

::: gauss_flows_maps.monotone.monotone_inverse

::: gauss_flows_maps.monotone.Chandrupatla
