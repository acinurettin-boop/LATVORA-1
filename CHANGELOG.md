# Changelog

All notable changes are listed here. Versions follow semantic versioning; [PUBLIC_API.md](PUBLIC_API.md) section 2
defines what each kind of release may change.

## Unreleased

Documentation and examples only; the package is unchanged.

* Example weights for crypto 4 h bars, as a separate release with their own license.
* A reproducible benchmark against EWMA, GARCH, HAR and a fixed distribution (`benchmarks/crypto_4h`).
* A Colab notebook that forecasts one coin (`examples/06_forecast_demo.ipynb`).
* The repository moved to `github.com/0xaci/LATVORA-1`.

## 1.42.2 - 2026-12-20

Improved numerical regression tests across CPU platforms and clarified internal training names. Training and inference calculations are unchanged.

### Highlights

* Full Hybrid is the default for fresh SELF and REL members at every bar size: TCN encoder, Transformer scale encoder,
  latent fusion, structured location, hybrid shape head, Gaussian mixture output and conformal quantile calibration.
* REL trains jointly with a cross-channel block; the frozen-base relational stage and the per-market forward gate
  remain available as options.
* 15-minute and 1-hour members start the mixture from a leptokurtic ladder (`net.gmm_init="lepto_ladder"`); the
  1-minute REL member uses it too.
* A frozen REL hidden location readout can be fitted, gated and stored.
* Daily SELF applies a bounded PIT median shift; 1-hour REL uses a long-history lag prior.

### Breaking changes

* None for the public API. Stored artifacts, checkpoints and continuations keep their recorded architecture.

### Install

```bash
pip install "latvora[cpu] @ git+https://github.com/0xaci/LATVORA-1@v1.42.2#subdirectory=rmf"
```

Install the PyTorch build for your device first; see the README.

### Not included

* No trained weights and no market data.
