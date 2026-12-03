# Training

`negative_log_likelihood` is the maximum-likelihood loss of any flow (a flowjax distribution, `SurVAEFlow` or `ClassCondFlow`), and `fit_gaussianization_flow` is a small loop around it with early stopping on a validation split. The docs notebooks train the same loss with [pipekit-train](https://github.com/jejjohnson/pipekit/tree/main/packages/pipekit-train), which is a docs dependency only.

The NumPyro bridges, a flow as a NumPyro distribution (`flow_to_numpyro`), a flow-based SVI guide (`FlowGuide`) and a NumPyro distribution as a flow base (`NumpyroBase`), live in [pyrox-flows](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-flows) since gauss_flows dropped its numpyro dependency.

::: gauss_flows_models.inference.negative_log_likelihood

::: gauss_flows_models.inference.fit_gaussianization_flow
