# Configuration

## Profiles

Every member is defined by a **profile**: the release key set for a variant (`SELF` or `REL`) and a bar size.

```python
from rmf import latvora as L
L.profile("SELF", 3600.0)["overrides"]     # the effective keys
L.plan("REL", 900.0)["built"]              # the real parameter counts of the network those keys build
```

Versioned profile files for 1 m, 15 m, 1 h, 4 h and 1 d are in [configs/models/](../configs/models). The 5 m profile,
like any other bar size, is generated from the class rule (`L.profile("SELF", 300.0)`).

`python rmf/scripts/latvora.py profile --variant SELF --bar-seconds 3600` prints the same document.

## Presets

| Preset | Meaning |
|---|---|
| Full Hybrid (default) | TCN encoder, Transformer scale encoder, latent fusion, structured location, hybrid shape, conformal calibration |
| `core` | the historical pooled profile; kept to reproduce earlier runs |

## Main switches

| Key | Default | Alternatives |
|---|---|---|
| `net.encoder` | `tcn` | `patch` |
| `net.scale_encoder` | `transformer` | `none`, `summary`, `tcn`, `gru`, `moderntcn` |
| `net.mixture_k` | 4 (8 at 1 m) | any positive count |
| `net.rel` | `none` (SELF), `xs` (REL) | |
| `net.cross_channel` | off (SELF), on (REL) | |
| `train.rel_stage` | `joint` | `frozen_base` (relational stage on a fixed SELF base) |
| `train.rel_forward_gate` | off | on: admit a market's loading only if it helps forward in time |
| `calibration.method` | `conformal_quantile` | `sigma_scale`, `stack_loglinear`, `none` |
| `feature.ladder`, `feature.rv_store` | off / empty | bind a finer store of the same instruments |
| `data.eval_dh` | six cells per bar class | any cells within the trained delay and horizon range |
| `train.deterministic` | off | on: reproducible CPU training |

Pass changes with `extra={...}` to `L.train`, or with `--set key=value` on the command line. Stored artifacts and
checkpoints keep their recorded configuration.

## Sizes

`size=` accepts `"core"`, widths such as `"w1024"`, or target parameter counts such as `"1m"`, `"10m"` or `2500000`.
`policy=` chooses how capacity is spread (`"width"` or `"balanced"`). A size is resolved to explicit keys before any
training. No gain from larger sizes has been measured.

## Search spaces

`L.hpo_space(variant, bar)` returns the release search space and the keys that may not be searched, with reasons.
`L.fine_tune_space(variant, bar)` returns the fine-tune space. Bounds are documented choices; no fine-tune search was
run.
