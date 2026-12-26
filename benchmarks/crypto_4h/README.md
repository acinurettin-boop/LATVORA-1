# LATVORA-1 against simple methods: crypto, 4 h bars

**Short answer:** with these example weights, LATVORA-1 does not beat simple volatility methods overall. Its 80 %
interval is close to the target. It was better than three of the five methods at 4 h and worse than four of them at 24 h.

![Average error and interval coverage per method](results/comparison.png)

## Setup

* **Data:** 391 USDT spot pairs, 4 h bars, 120,733 forecasts issued from 2026-10-01 to 2026-12-25.
* **Unseen:** the weights were trained on 2026-05-25 to 2026-08-01 and calibrated on 2026-08-01 to 2026-10-01. Every
  simple method was also fitted only on bars that closed before 2026-10-01. The test period was scored once for this
  comparison, and nothing was tuned on it.
* **Score:** CRPS of the full predictive distribution, divided by the same EWMA volatility for every method. Lower is
  better.
* **Uncertainty:** 95 % intervals from resampling whole calendar weeks. There are only 13 weeks, and coins move
  together, so the intervals are wide and approximate.

## Results

| Method | Error (scaled CRPS) | Inside 80 % interval | Inside 95 % interval | Below the 5 % quantile |
|---|---|---|---|---|
| HAR + empirical shape | **0.4915** | 81.9 % | 95.7 % | 5.9 % |
| GARCH(1,1) + empirical shape | 0.4923 | 80.3 % | 95.0 % | 6.3 % |
| EWMA + empirical shape | 0.4934 | 83.2 % | 96.5 % | 4.9 % |
| LATVORA-1 REL 4 h | 0.4954 | 79.4 % | 95.7 % | 7.0 % |
| Fixed historical distribution | 0.4955 | 77.9 % | 94.1 % | 6.6 % |
| EWMA normal | 0.5008 | 86.0 % | 95.2 % | 4.7 % |
| *Target* | | *80 %* | *95 %* | *5 %* |

LATVORA minus each method, with its 95 % interval. Negative means LATVORA is better; **bold** means the interval
excludes zero.

| Method | 4 h ahead | 12 h ahead | 24 h ahead |
|---|---|---|---|
| HAR + empirical shape | -0.0028 (-0.0066 to +0.0007) | +0.0033 (-0.0053 to +0.0113) | **+0.0112** (+0.0051 to +0.0173) |
| GARCH(1,1) + empirical shape | -0.0030 (-0.0064 to +0.0008) | +0.0019 (-0.0069 to +0.0100) | **+0.0104** (+0.0044 to +0.0166) |
| EWMA + empirical shape | **-0.0041** (-0.0076 to -0.0006) | +0.0000 (-0.0091 to +0.0085) | **+0.0101** (+0.0036 to +0.0167) |
| Fixed historical distribution | **-0.0058** (-0.0100 to -0.0014) | -0.0018 (-0.0111 to +0.0069) | **+0.0074** (+0.0010 to +0.0136) |
| EWMA normal | **-0.0114** (-0.0152 to -0.0081) | **-0.0078** (-0.0157 to -0.0003) | +0.0031 (-0.0024 to +0.0087) |

What this shows:

* **4 h ahead:** LATVORA has the lowest error, but the difference from HAR and GARCH is not resolved.
* **24 h ahead:** HAR, GARCH, EWMA with an empirical shape and even a fixed distribution are better.
* **Downside risk:** losses fell below its 5 % quantile 7.0 % of the time, so it understated downside risk.
* **Direction:** the AUC of `P(up)` was 0.533 (0.489 to 0.575), 0.524 (0.489 to 0.554) and 0.531 (0.497 to 0.560) at 4, 12 and 24 h. All three intervals include 0.5, so no
  direction skill is shown.

The result is for these weights only: about two months of training data, one market and one test period. It does not
measure what the architecture can do with more data. No trading cost or profit was measured.

## Example weights

The three seeds are in the [weights-crypto-4h-v1 release](https://github.com/0xaci/LATVORA-1/releases/tag/weights-crypto-4h-v1).
They were trained with a newer development version. Two direction heads that v1.42.2 does not have were removed; all
other tensors are unchanged, and the scores above are for the published files run with v1.42.2.

The weights are derived from [Binance Vision](https://data.binance.vision/) market data and are licensed under
**[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**, noncommercial use only. A commercial
license for the LATVORA code does not cover them. This project is not affiliated with or endorsed by Binance.

## Run it yourself

```bash
pip install "latvora[cpu] @ git+https://github.com/0xaci/LATVORA-1@v1.42.2#subdirectory=rmf" matplotlib
python demo.py --weights weights --symbol BTCUSDT        # one forecast, about a minute on a CPU
```

The full comparison takes a few CPU hours, so split it into processes with `--part`:

```bash
python benchmark.py download --work work
python benchmark.py predict  --work work --weights weights --part 0/8    # ... to 7/8
python benchmark.py score    --work work --out results
python chart.py results
```

Bars are downloaded from the provider's public API under its own terms and are not part of this repository.
