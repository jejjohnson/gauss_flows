# Changelog

## [0.3.2](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-maps-v0.3.1...gauss-flows-maps-v0.3.2) (2026-12-30)


### Bug Fixes

* keep the linear layers from holding a dense matrix per row ([#313](https://github.com/jejjohnson/gauss_flows/issues/313)) ([fc5a533](https://github.com/jejjohnson/gauss_flows/commit/fc5a533fe4c951044c6e03da727104a38a742fb2)), refs [#309](https://github.com/jejjohnson/gauss_flows/issues/309) [#310](https://github.com/jejjohnson/gauss_flows/issues/310) [#311](https://github.com/jejjohnson/gauss_flows/issues/311) [#312](https://github.com/jejjohnson/gauss_flows/issues/312)

## [0.3.1](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-maps-v0.3.0...gauss-flows-maps-v0.3.1) (2026-12-03)


### Features

* **inference:** fit flows on gauss_flows's own loss and loop, without flowjax.train ([10a8b4a](https://github.com/jejjohnson/gauss_flows/commit/10a8b4ac9e0b97a891a00d7a66107d3ed5d91c5e)), closes [#221](https://github.com/jejjohnson/gauss_flows/issues/221)
* **inference:** fit flows on gauss_flows's own loss and loop, without flowjax.train ([#222](https://github.com/jejjohnson/gauss_flows/issues/222)) ([edf8a2e](https://github.com/jejjohnson/gauss_flows/commit/edf8a2e14aee15c2fae58634b18b68bf01c9f789))

## [0.3.0](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-maps-v0.2.1...gauss-flows-maps-v0.3.0) (2026-12-02)


### ⚠ BREAKING CHANGES

* **transforms:** Conditioner and ConditionalDiagGaussian lose context_net, param_net and cond_shape and hold a modulation built from cond_dim, nn_width, nn_depth, activation, readout_scale and scale_map. ContinuousAffineCoupling loses nn, n_hidden and n_layers, and GINCoupling loses nn; both hold a modulation. The flowjax-built couplings start with a zero conditioner readout.
* **distributions:** GaussianMixture loses log_scale, strict_tril, log_weights and _build_L; it stores scale_tril, a Cholesky factor or exp leaf per component, and weights, a Simplex leaf. GaussianMixture.from_fitted starts a mixture from fitted values.
* **maps:** ActNorm.log_scale and ActNorm1D.log_scale become scale; GeneralizedDivisiveNormalization raw_beta and raw_gamma become beta and gamma; MixtureGaussianCDF.log_scales and MixtureLogisticCDF.log_scales become scales. Each is a paramax Parameterize leaf of the positive value.
* **maps:** the condition argument of every conditioner is renamed from z to c and is positional-only. gamma_activation one_plus_tanh now computes 2 sigmoid r in place of 1 + tanh r, so trained layers change. GammaActivation and _GAMMA_ACTIVATIONS are removed.

### Features

* **distributions:** gaussian mixtures and the deep-sigmoid transformer store their parameters through the reparametrisation maps ([#214](https://github.com/jejjohnson/gauss_flows/issues/214)) ([decae8f](https://github.com/jejjohnson/gauss_flows/commit/decae8f5579f2de0b170f3d561520517cf2814a8)), closes [#190](https://github.com/jejjohnson/gauss_flows/issues/190)
* **maps:** positive parameters and elementwise bijections use the reparametrisation maps ([#213](https://github.com/jejjohnson/gauss_flows/issues/213)) ([953b57a](https://github.com/jejjohnson/gauss_flows/commit/953b57aa320ec8b5ff2fe03ece34b93ce40b4bf6)), closes [#181](https://github.com/jejjohnson/gauss_flows/issues/181)
* **maps:** the affine modulation takes any positive map, a trunk and a public modulation ([#212](https://github.com/jejjohnson/gauss_flows/issues/212)) ([f86489c](https://github.com/jejjohnson/gauss_flows/commit/f86489cc2e928fb06fa778ae3b731eb82262699f)), closes [#178](https://github.com/jejjohnson/gauss_flows/issues/178)
* **transforms:** conditional layers wrap the shared affine modulation and start as the identity ([#215](https://github.com/jejjohnson/gauss_flows/issues/215)) ([dd9d7fb](https://github.com/jejjohnson/gauss_flows/commit/dd9d7fb048e960bf6949678d497955fad6485dd1)), closes [#180](https://github.com/jejjohnson/gauss_flows/issues/180)


### Bug Fixes

* **maps:** conditioners start as the identity for every condition ([#211](https://github.com/jejjohnson/gauss_flows/issues/211)) ([1dd5e5d](https://github.com/jejjohnson/gauss_flows/commit/1dd5e5dd47b692ab129917c6549ffdf933d53fba)), closes [#177](https://github.com/jejjohnson/gauss_flows/issues/177)

## [0.2.1](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-maps-v0.2.0...gauss-flows-maps-v0.2.1) (2026-12-01)


### Features

* **maps:** conditioners move in from geonnax, with no behaviour change ([#200](https://github.com/jejjohnson/gauss_flows/issues/200)) ([b2bda65](https://github.com/jejjohnson/gauss_flows/commit/b2bda65e4762bab984065f8047f11b47a9c5a037))
* **maps:** monotone_inverse and Chandrupatla in gauss_flows_maps.monotone ([#198](https://github.com/jejjohnson/gauss_flows/issues/198)) ([7d90e0b](https://github.com/jejjohnson/gauss_flows/commit/7d90e0b381c21b48a148663b4de576ac612e9f93)), closes [#166](https://github.com/jejjohnson/gauss_flows/issues/166)
* **maps:** reparametrisation maps in gauss_flows_maps.reparam ([ee4f9f1](https://github.com/jejjohnson/gauss_flows/commit/ee4f9f1ba8fa7ee4593f2755145ffc025010b5d7))


### Bug Fixes

* **maps:** the generated layer of HyperLinear starts at its target's initial variance ([db56722](https://github.com/jejjohnson/gauss_flows/commit/db567228a7293b0821e7a369dd64405ca30a72d5))

## [0.2.0](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-maps-v0.1.9...gauss-flows-maps-v0.2.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* gauss_flows is split into two packages: every public name moves from `gauss_flows` to a module of `gauss_flows_maps` (bijections, surjections, conditioning, sphere) or `gauss_flows_models` (flows, filters, distributions, inference, info_theory); [#195](https://github.com/jejjohnson/gauss_flows/pull/195) lists where each name went.
* gauss_flows.NumpyroBase is now pyrox_flows.NumpyroBase, gauss_flows.FlowDist is now pyrox_flows.flow_to_numpyro, and gauss_flows.FlowGuide is now pyrox_flows.FlowGuide.

### Build System

* gauss_flows becomes a uv workspace of gauss-flows-maps and gauss-flows-models ([#195](https://github.com/jejjohnson/gauss_flows/issues/195)) ([a9b5e06](https://github.com/jejjohnson/gauss_flows/commit/a9b5e063ca2b5fbcc5f9925f4d1845e5681e0b86))

## Changelog
