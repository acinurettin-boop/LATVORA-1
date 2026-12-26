# LATVORA-1

**How far could the price move, and how likely is that?** LATVORA-1 answers with a full probability range instead of a
single price. It is a research toolkit for training and testing calibrated forecasts of market risk.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/0xaci/LATVORA-1/blob/main/examples/06_forecast_demo.ipynb)
[Benchmark](benchmarks/crypto_4h) | [Releases](https://github.com/0xaci/LATVORA-1/releases) | [Evaluation](docs/evaluation.md)

![Example forecast: 50, 80 and 95 percent price ranges for the next 24 hours](docs/forecast_example.png)

* **Get a range, not a guess:** quantiles, intervals and `P(up)` at several horizons, from bars (OHLCV) of one or many
  instruments.
* **Check the promise:** calibration, coverage and leakage rules are part of the package.
* **Try it first:** example weights for crypto 4 h bars run on a CPU. Train your own members with the same code.

## Does it beat simple methods?

**Not overall, with the published example weights.** On 120,733 unseen forecasts for 391 coins (October to December
2026), its 80 % interval held 79.4 % of outcomes. Its average error was slightly higher than HAR and GARCH, though that
difference is within the noise. At 24 hours it was clearly worse; at 4 hours it matched HAR and GARCH.

![Average error and interval coverage of LATVORA and five simple methods](benchmarks/crypto_4h/results/comparison.png)

The [benchmark folder](benchmarks/crypto_4h) has the full tables, the limits and the script, so you can check the result
or try to beat it.

## Two model variants

* **LATVORA-1-SELF** reads each instrument's own history.
* **LATVORA-1-REL** adds same-market (cross-sectional) statistics of peer instruments and a cross-channel block,
  trained jointly with the rest of the network.

The output is a calibrated Gaussian mixture of the future log return.

> **Source-available, not open source.** LATVORA is licensed under the
> [PolyForm Noncommercial License 1.0.0](LICENSE). Noncommercial use is free. Commercial use needs a separate
> commercial license; see [Commercial licensing](#commercial-licensing).

> **Not investment advice.** LATVORA produces statistical forecasts. It does not show profitability. Its daily
> direction skill was indistinguishable from chance in our rolling-origin evaluation, and the 4 h example weights show no
> direction skill either (see [docs/evaluation.md](docs/evaluation.md)). You decide how, and whether, to use its output.

## What is inside

| Area | Default (Full Hybrid) |
|---|---|
| Sequence encoder | Temporal convolution (TCN) over the lookback window |
| Scale encoder | Transformer over realised-volatility features |
| Fusion | Latent fusion of the location and scale paths |
| Relational block (REL) | Same-market peer statistics and a cross-channel block, trained jointly; an optional per-market forward gate |
| Output law | Gaussian mixture (4 components; 8 at 1 m) of the log return per (delay, horizon) cell |
| Calibration | Conformal quantile calibration fitted on the selection period |
| Resolutions | 1 m, 5 m, 15 m, 1 h, 4 h, 1 d profiles (other bar sizes are configuration) |
| Training | Point-in-time sampling (as-of rules), deterministic CPU mode, resumable checkpoints |
| Lifecycle | Fine-tune, incremental update with replay and gate, model registry, forecast ledger, drift monitor |

[docs/architecture.md](docs/architecture.md) describes the model, and [docs/configuration.md](docs/configuration.md)
lists the main switches.

## Install

Python 3.12 is required. Install PyTorch for your device first, then the package:

```bash
pip install "latvora[cpu] @ git+https://github.com/0xaci/LATVORA-1@v1.42.2#subdirectory=rmf"
```

The distribution is named `latvora`, and the import name is `rmf`. The extras `cpu`, `cuda` and `rocm` all require
`torch>=2.9.1,<3`. The device is chosen by the PyTorch build you install:

* **CPU**: PyPI torch (on Linux, use the CPU wheel index `https://download.pytorch.org/whl/cpu`).
* **NVIDIA CUDA**: the CUDA build of torch from `https://download.pytorch.org/whl/`. This was **not verified** for this
  release.
* **AMD ROCm**: the vendor ROCm build of torch, installed first. Earlier releases were tested on Windows with torch
  2.9.1+rocm7.2.1; this release was verified on CPU only.

A `cuda` request without a GPU build of torch is refused with a `DeviceError`. It never silently falls back to CPU.

Check the installation (synthetic data, CPU, a few minutes):

```bash
python -m rmf.smoke --bars 3600
```

## Quick start

The [examples/](examples) folder holds five short scripts and a notebook. The scripts run on the bundled synthetic bars, which are test
data of known structure, not market data:

| Script | What it shows |
|---|---|
| `01_smoke.py` | the installed-package smoke test |
| `02_validate_bars.py` | the input contract `latvora-bars/v1` and its typed refusals |
| `03_profile_and_plan.py` | the release profile and the real parameter count of each member |
| `04_train_self.py` | training one SELF member (about 15 s on a CPU) |
| `05_predict.py` | forecasts of the trained member |
| `06_forecast_demo.ipynb` | a forecast on real 4 h bars with the example weights (Colab) |

```python
from rmf import latvora as L

report = L.train("SELF", 3600.0, panels=[{"name": "P-MY", "path": "data/stores/hourly", "bar_seconds": 3600.0}],
                 split={"train_start": "...", "train_end": "...", "validation_start": "...", "validation_end": "..."},
                 out_dir="runs/self", device="cpu")
rows = L.predict(report["artifacts"]["self"], "data/stores/hourly", ["AAA@3600.0"], context=[],
                 asof="2024-06-28T20:00:00+00:00", queries=[[1, 1], [1, 6], [1, 24]], device="cpu")["rows"]
```

The command line `python rmf/scripts/latvora.py --help` has one sub-command per facade function.

## Documentation

| Document | Content |
|---|---|
| [docs/architecture.md](docs/architecture.md) | model structure, SELF vs REL, training stages |
| [docs/data_format.md](docs/data_format.md) | bars, stores, point-in-time rules |
| [docs/configuration.md](docs/configuration.md) | profiles, presets, sizes, main switches |
| [docs/calibration.md](docs/calibration.md) | conformal PIT calibration, recalibration, decision surface |
| [docs/evaluation.md](docs/evaluation.md) | what was measured, including negative results |
| [PUBLIC_API.md](PUBLIC_API.md) | the frozen public surface and the compatibility rule |
| [CHANGELOG.md](CHANGELOG.md) | release notes |

## Data

LATVORA ships no market data. You bring your own bars and are responsible for the terms of your data provider. Some providers restrict the redistribution of models trained on their data.

## Example weights

The [weights-crypto-4h-v1](https://github.com/0xaci/LATVORA-1/releases/tag/weights-crypto-4h-v1) release holds three seeds of a REL member for
crypto 4 h bars. They derive from Binance Vision data and have their own license,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): noncommercial use only, also for holders of a
commercial LATVORA license. The project is not affiliated with or endorsed by Binance.

## Licensing

The LATVORA code is released under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](LICENSE)):

* **Allowed without a commercial license:** personal use, research, study, hobby projects, and use by noncommercial
  organizations such as charities, educational and public research institutions, and government bodies. These
  conditions are defined in the license.
* **Requires a commercial license:** use for any commercial purpose, by anyone. This includes companies and
  individuals, for example in a paid product or service, internal business use, or trading for a business.

The license text is binding; this summary is not legal advice.

### Commercial licensing

To ask about a commercial license, open a thread in the **Commercial licensing** category of
[GitHub Discussions](https://github.com/0xaci/LATVORA-1/discussions). See
[COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md).

## Contributing

Pull requests are not accepted at this time. Bug reports are welcome as
[issues](https://github.com/0xaci/LATVORA-1/issues). Report security problems as described in
[SECURITY.md](SECURITY.md).

## Citation

If you use LATVORA in research, please cite it ([CITATION.cff](CITATION.cff)).

## Third-party notices

Parts of `rmf/src/rmf/models/_legacy_query.py` adapt SLEEF approximations (Boost Software License 1.0). The notice is
kept in [rmf/src/rmf/integration/SLEEF.md](rmf/src/rmf/integration/SLEEF.md).

Copyright (c) 2026 0xaci.
