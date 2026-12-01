# Training

`fit_gaussianization_flow` is the maximum-likelihood training loop (a thin wrapper over `flowjax.train.fit_to_data`) for fitting a flow to samples.

The NumPyro bridges, a flow as a NumPyro distribution (`flow_to_numpyro`), a flow-based SVI guide (`FlowGuide`) and a NumPyro distribution as a flow base (`NumpyroBase`), live in [pyrox-flows](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-flows) since gauss_flows dropped its numpyro dependency.

::: gauss_flows_models.inference.fit_gaussianization_flow
