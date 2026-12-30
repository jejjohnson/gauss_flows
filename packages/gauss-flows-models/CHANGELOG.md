# Changelog

## [0.3.3](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-models-v0.3.2...gauss-flows-models-v0.3.3) (2026-12-30)


### Bug Fixes

* keep the linear layers from holding a dense matrix per row ([#313](https://github.com/jejjohnson/gauss_flows/issues/313)) ([fc5a533](https://github.com/jejjohnson/gauss_flows/commit/fc5a533fe4c951044c6e03da727104a38a742fb2)), refs [#309](https://github.com/jejjohnson/gauss_flows/issues/309) [#310](https://github.com/jejjohnson/gauss_flows/issues/310) [#311](https://github.com/jejjohnson/gauss_flows/issues/311) [#312](https://github.com/jejjohnson/gauss_flows/issues/312)

## [0.3.2](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-models-v0.3.1...gauss-flows-models-v0.3.2) (2026-12-05)


### Bug Fixes

* **deps:** gauss-flows-models declares gaussx-linalg and gaussx-infer in place of gaussx ([b722f05](https://github.com/jejjohnson/gauss_flows/commit/b722f05c97a1ee4fff14a343c4f65c95ddcd04c5))

## [0.3.1](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-models-v0.3.0...gauss-flows-models-v0.3.1) (2026-12-03)


### Features

* **inference:** fit flows on gauss_flows's own loss and loop, without flowjax.train ([10a8b4a](https://github.com/jejjohnson/gauss_flows/commit/10a8b4ac9e0b97a891a00d7a66107d3ed5d91c5e)), closes [#221](https://github.com/jejjohnson/gauss_flows/issues/221)
* **inference:** fit flows on gauss_flows's own loss and loop, without flowjax.train ([#222](https://github.com/jejjohnson/gauss_flows/issues/222)) ([edf8a2e](https://github.com/jejjohnson/gauss_flows/commit/edf8a2e14aee15c2fae58634b18b68bf01c9f789))


### Bug Fixes

* **inference:** map one condition per row for keyed flows ([53a6c35](https://github.com/jejjohnson/gauss_flows/commit/53a6c350a28d0919288c49fbb5bd16167bae3926))

## [0.3.0](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-models-v0.2.0...gauss-flows-models-v0.3.0) (2026-12-02)


### ⚠ BREAKING CHANGES

* **transforms:** Conditioner and ConditionalDiagGaussian lose context_net, param_net and cond_shape and hold a modulation built from cond_dim, nn_width, nn_depth, activation, readout_scale and scale_map. ContinuousAffineCoupling loses nn, n_hidden and n_layers, and GINCoupling loses nn; both hold a modulation. The flowjax-built couplings start with a zero conditioner readout.
* **distributions:** GaussianMixture loses log_scale, strict_tril, log_weights and _build_L; it stores scale_tril, a Cholesky factor or exp leaf per component, and weights, a Simplex leaf. GaussianMixture.from_fitted starts a mixture from fitted values.
* **maps:** ActNorm.log_scale and ActNorm1D.log_scale become scale; GeneralizedDivisiveNormalization raw_beta and raw_gamma become beta and gamma; MixtureGaussianCDF.log_scales and MixtureLogisticCDF.log_scales become scales. Each is a paramax Parameterize leaf of the positive value.
* **distributions:** GaussianPCA is removed in favour of LowRankGaussian, whose rank argument replaces latent_dim and whose log_noise_scale field replaces log_sigma.

### Features

* **distributions:** a GMRFBase over gaussx's Gaussian Markov random fields ([#207](https://github.com/jejjohnson/gauss_flows/issues/207)) ([349b8c5](https://github.com/jejjohnson/gauss_flows/commit/349b8c5726a5d02b1cba3f27b057fcbf11c540b6)), closes [#188](https://github.com/jejjohnson/gauss_flows/issues/188)
* **distributions:** a LinearGaussianSSM base on gaussx's Kalman filter, with a Gaussian-process constructor ([#206](https://github.com/jejjohnson/gauss_flows/issues/206)) ([7710269](https://github.com/jejjohnson/gauss_flows/commit/77102696393013c0646fbf3d73cc37d63d12c57c)), closes [#186](https://github.com/jejjohnson/gauss_flows/issues/186)
* **distributions:** a LowRankGaussian replaces GaussianPCA, and the full-covariance mixture runs on gaussx ([#209](https://github.com/jejjohnson/gauss_flows/issues/209)) ([83381ac](https://github.com/jejjohnson/gauss_flows/commit/83381ac00b69b1c9d546613e5b4db31d16e40faf)), closes [#184](https://github.com/jejjohnson/gauss_flows/issues/184) [#138](https://github.com/jejjohnson/gauss_flows/issues/138)
* **distributions:** a StructuredGaussian base for any gaussx covariance operator ([#210](https://github.com/jejjohnson/gauss_flows/issues/210)) ([787c33c](https://github.com/jejjohnson/gauss_flows/commit/787c33c8306abc415d615e8a3408ed4e388f644a)), closes [#187](https://github.com/jejjohnson/gauss_flows/issues/187)
* **distributions:** gaussian mixtures and the deep-sigmoid transformer store their parameters through the reparametrisation maps ([#214](https://github.com/jejjohnson/gauss_flows/issues/214)) ([decae8f](https://github.com/jejjohnson/gauss_flows/commit/decae8f5579f2de0b170f3d561520517cf2814a8)), closes [#190](https://github.com/jejjohnson/gauss_flows/issues/190)
* **info_theory:** the Gaussian entropy and KL divergence come from gaussx, on any covariance operator ([#205](https://github.com/jejjohnson/gauss_flows/issues/205)) ([6337997](https://github.com/jejjohnson/gauss_flows/commit/633799782582f8ce7150de35c12cf4a567e8219b)), closes [#185](https://github.com/jejjohnson/gauss_flows/issues/185)
* **maps:** positive parameters and elementwise bijections use the reparametrisation maps ([#213](https://github.com/jejjohnson/gauss_flows/issues/213)) ([953b57a](https://github.com/jejjohnson/gauss_flows/commit/953b57aa320ec8b5ff2fe03ece34b93ce40b4bf6)), closes [#181](https://github.com/jejjohnson/gauss_flows/issues/181)
* **transforms:** conditional layers wrap the shared affine modulation and start as the identity ([#215](https://github.com/jejjohnson/gauss_flows/issues/215)) ([dd9d7fb](https://github.com/jejjohnson/gauss_flows/commit/dd9d7fb048e960bf6949678d497955fad6485dd1)), closes [#180](https://github.com/jejjohnson/gauss_flows/issues/180)

## [0.2.0](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-models-v0.1.9...gauss-flows-models-v0.2.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* gauss_flows is split into two packages: every public name moves from `gauss_flows` to a module of `gauss_flows_maps` (bijections, surjections, conditioning, sphere) or `gauss_flows_models` (flows, filters, distributions, inference, info_theory); [#195](https://github.com/jejjohnson/gauss_flows/pull/195) lists where each name went.
* gauss_flows.NumpyroBase is now pyrox_flows.NumpyroBase, gauss_flows.FlowDist is now pyrox_flows.flow_to_numpyro, and gauss_flows.FlowGuide is now pyrox_flows.FlowGuide.

### Build System

* gauss_flows becomes a uv workspace of gauss-flows-maps and gauss-flows-models ([#195](https://github.com/jejjohnson/gauss_flows/issues/195)) ([a9b5e06](https://github.com/jejjohnson/gauss_flows/commit/a9b5e063ca2b5fbcc5f9925f4d1845e5681e0b86))

## Changelog
