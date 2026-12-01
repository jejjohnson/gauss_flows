# gauss-flows-maps

Invertible and conditioned maps for normalizing flows in JAX: the bijections, surjections, conditioning and sphere maps of [gauss_flows](https://github.com/jejjohnson/gauss_flows).

It is the light half of the gauss_flows workspace: a Core-layer package that geonnax, argminax, sesmax and pyrox can import without the flows, filters and their dependencies (diffrax, matfree, scikit-learn), which live in `gauss-flows-models`.

```python
from gauss_flows_maps.bijections import AffineCoupling, MixtureGaussianCDF
from gauss_flows_maps.conditioning import Conditioner
```

Modules: `bijections`, `surjections`, `conditioning`, `sphere`, `monotone`, `reparam`.
