"""Drift monitor (rmf/monitor.py; rmf/scripts/monitor.py).

Pure functions on synthetic PIT / sCRPS series with a KNOWN generator (a standard-normal forecast of a normal outcome),
then the ledger wrapper on hand-made ledgers (the helpers of ``test_feedback``).  CPU, numpy only for the statistics.

Stated at the defaults (``monitor.DEFAULTS``) and measured here (printed; the asserted bounds are looser than the
measurement by a margin for the number of seeds):

* calibrated, independent rows: any alarm of the report in at most 2 % of 400 seeds at 1 000 rows; the Page-Hinkley
  alarm alone in at most 1 % of 400 seeds over 2 000 tested rows;
* the outcome's standard deviation grows by a factor 1.5 after row 500: the Page-Hinkley alarm comes within 300 rows of
  the change in at least 95 % of 200 seeds, the report recommends a core refit in every seed; factor 2: within 100 rows
  in at least 98 %;
* exceedances at the right 5 % rate that cluster (P(hit | hit) = 0.5): Christoffersen's test rejects at the 1 % level in
  at least 99 % of 100 seeds while the unconditional rate stays at 5 %.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from rmf import monitor as M
from rmf.ledger import CLASS_LIVE, Ledger
from test_feedback import SA, SB, SIG, WARM, Clock, _dump, _fc, _live_loop, _parent, _store

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "monitor.py"
SQPI = 1.0 / math.sqrt(math.pi)
_ERF = np.vectorize(math.erf, otypes=[np.float64])


def _cdf(x):
    return 0.5 * (1.0 + _ERF(np.asarray(x, dtype=np.float64) / math.sqrt(2.0)))


def _crps(y):
    """CRPS of the standard-normal forecast at ``y`` (closed form); its mean under ``y ~ N(0, 1)`` is 1 / sqrt(pi)."""
    return y * (2.0 * _cdf(y) - 1.0) + 2.0 * np.exp(-0.5 * y * y) / math.sqrt(2.0 * math.pi) - SQPI


def _series(seed: int, n: int, shift_at: int | None = None, factor: float = 1.0):
    """PIT and sCRPS of ``n`` independent standard-normal forecasts; from ``shift_at`` on the outcome's sd is ``factor``."""
    y = np.random.default_rng([seed, 77]).standard_normal(n)
    if shift_at is not None:
        y[shift_at:] *= factor
    return _cdf(y), _crps(y)


def _clustered(seed: int, n: int, p: float = 0.05, p11: float = 0.5):
    """PIT values whose lower-tail exceedances ``u < p`` follow a two-state Markov chain with the stationary rate ``p`` and
    ``P(hit | hit) = p11``; inside / outside the tail the PIT is uniform, so its marginal law is uniform."""
    rng = np.random.default_rng([seed, 78])
    p01 = p * (1.0 - p11) / (1.0 - p)
    r, h = rng.random(n), np.zeros(n, dtype=bool)
    h[0] = r[0] < p
    for t in range(1, n):
        h[t] = r[t] < (p11 if h[t - 1] else p01)
    return np.where(h, rng.random(n) * p, p + rng.random(n) * (1.0 - p)), h


# ================================================================================================ the statistics
def test_distribution_helpers():
    assert M.chi2_sf_1(3.841458820694124) == pytest.approx(0.05, rel=1e-9)
    assert M.chi2_sf_1(0.0) == 1.0 and M.chi2_sf_1(-1.0) == 1.0
    # exact binomial: n = 10, p = 0.5, k = 2 -> outcomes 0, 1, 2, 8, 9, 10: 2 * (1 + 10 + 45) / 1024
    assert M.binom_two_sided_p(2, 10, 0.5) == pytest.approx(112 / 1024, rel=1e-12)
    assert M.binom_two_sided_p(5, 10, 0.5) == pytest.approx(1.0)
    # asymmetric: n = 5, p = 0.2, k = 3: P(3) = 0.0512; outcomes at most as likely: 3, 4, 5 -> 0.0512 + 0.0064 + 0.00032
    assert M.binom_two_sided_p(3, 5, 0.2) == pytest.approx(0.05792, rel=1e-12)
    assert np.exp(M.binom_log_pmf(40, 0.3)).sum() == pytest.approx(1.0, rel=1e-12)
    # Fisher: the classical tea-tasting table [[3, 1], [1, 3]] -> 34 / 70
    assert M.fisher_exact_p([[3, 1], [1, 3]]) == pytest.approx(34 / 70, rel=1e-12)
    assert M.fisher_exact_p([[4, 0], [0, 4]]) == pytest.approx(2 / 70, rel=1e-12)
    assert M.fisher_exact_p([[5, 5], [0, 0]]) == 1.0
    with pytest.raises(M.MonitorError):
        M.binom_two_sided_p(3, 2, 0.5)


def test_page_hinkley_is_the_cusum_recursion_and_reads_only_the_past():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(400)
    x[250:] += 2.0
    r = M.page_hinkley(x, delta=0.5, lam=8.0, ref_mean=0.0, ref_sd=1.0)
    g, gs = 0.0, []
    for v in x:                                                     # the textbook recursion
        g = max(0.0, g + v - 0.5)
        gs.append(g)
    first = next(i for i, v in enumerate(gs) if v > 8.0)
    assert r["alarm"] is True and r["alarm_index"] == first >= 250 and r["alarm_after"] == first + 1
    assert r["statistic_max"] == pytest.approx(max(gs), rel=1e-12) and r["statistic_last"] == pytest.approx(gs[-1], rel=1e-12)
    # the classical Page-Hinkley form m_t - min m_s is the same statistic
    m = np.cumsum(x - 0.5)
    assert np.allclose(m - np.minimum(np.minimum.accumulate(m), 0.0), gs, rtol=0, atol=1e-9)
    # nothing after the alarm changes where it is raised
    assert M.page_hinkley(np.r_[x[:first + 1], 100.0 * np.ones(50)], delta=0.5, lam=8.0, ref_mean=0.0,
                          ref_sd=1.0)["alarm_index"] == first
    # an estimated reference: the first ref_n rows are not tested, a decrease of the mean is not an alarm
    e = M.page_hinkley(x, delta=0.5, lam=8.0, ref_n=100)
    assert e["ref_n"] == 100 and e["n_tested"] == 300 and e["alarm_index"] >= 250
    assert e["ref_mean"] == pytest.approx(x[:100].mean()) and e["ref_sd"] == pytest.approx(x[:100].std(ddof=1))
    assert M.page_hinkley(-x, delta=0.5, lam=8.0, ref_mean=0.0, ref_sd=1.0)["alarm"] is False
    assert M.page_hinkley(x[:50], ref_n=100)["status"] == "insufficient"
    assert M.page_hinkley(np.ones(300), ref_n=100)["status"] == "insufficient"          # a reference without spread
    with pytest.raises(M.MonitorError):
        M.page_hinkley(x, ref_mean=0.0)
    with pytest.raises(M.MonitorError):
        M.page_hinkley(np.r_[x, np.nan])


def test_coverage_exceedance_and_pit_variance_definitions():
    u = np.array([0.05, 0.1, 0.5, 0.9, 0.95, 0.3, 0.7, 0.99, 0.01, 0.6])
    assert M.central_hits(u, 0.8).tolist() == [False, True, True, True, False, True, True, False, False, True]
    assert M.rolling_mean([1, 0, 1, 1], 2).tolist() == [0.5, 0.5, 1.0] and M.rolling_mean([1, 0], 3).size == 0
    c = M.coverage_test(u, level=0.8, window=5)
    assert c["overall"] == 0.6 and c["last"] == 0.6 and c["hits_last"] == 3
    assert c["rolling_min"] == 0.4 and c["rolling_max"] == 0.8      # windows of five rows: 3, 4, 4, 3, 2, 3 hits
    assert c["p_value"] == pytest.approx(M.binom_two_sided_p(3, 5, 0.8))
    assert M.coverage_test(u, window=50)["status"] == "insufficient"
    assert M.exceedances(u, 0.05, "lower").sum() == 1 and M.exceedances(u, 0.05, "upper").sum() == 1
    # Kupiec by hand: n = 200, x = 20, p = 0.05
    h = np.zeros(200, dtype=bool)
    h[::10] = True
    k = M.kupiec(h, 0.05)
    lr = -2 * (180 * math.log(0.95) + 20 * math.log(0.05)) + 2 * (180 * math.log(0.9) + 20 * math.log(0.1))
    assert k["exceedances"] == 20 and k["rate"] == 0.1 and k["lr"] == pytest.approx(lr, rel=1e-12)
    assert k["p_value_lr"] == pytest.approx(M.chi2_sf_1(lr)) and k["p_value"] == pytest.approx(M.binom_two_sided_p(20, 200, 0.05))
    assert M.kupiec(h, 0.01)["status"] == "insufficient"                         # 200 * 0.01 < 5 expected exceedances
    assert M.kupiec(np.zeros(1000, dtype=bool), 0.05)["lr"] == pytest.approx(-2 * 1000 * math.log(0.95))
    # PIT dispersion: the exact second moment, its z and the direction
    v = M.pit_variance_test(u)
    m2 = float(((u - 0.5) ** 2).mean())
    assert v["second_moment"] == pytest.approx(m2) and v["z"] == pytest.approx((m2 - 1 / 12) / math.sqrt(1 / 1800))
    assert v["direction"] == "too_narrow" and v["variance"] == pytest.approx(u.var(ddof=1))
    grid = (np.arange(2000) + 0.5) / 2000
    assert abs(M.pit_variance_test(grid)["z"]) < 1e-3 and M.pit_variance_test(0.5 + 0.2 * (grid - 0.5))["direction"] == "too_wide"
    with pytest.raises(M.MonitorError):
        M.central_hits([1.2], 0.8)
    with pytest.raises(M.MonitorError):
        M.exceedances(u, 0.7)


def test_christoffersen_counts_transitions_inside_series_and_rejects_clusters():
    h = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 1], dtype=bool)
    assert M.transition_counts(h).tolist() == [[2, 3], [2, 2]]
    # two series interleaved: the pairs never straddle them
    s = np.array([0, 1] * 5)
    a, b = h[s == 0], h[s == 1]
    assert (M.transition_counts(h, s) == M.transition_counts(a) + M.transition_counts(b)).all()
    # the likelihood ratio by hand
    hits =np.r_[np.zeros(151, dtype=bool), np.tile([True] * 4 + [False], 10)][:201]
    c = M.transition_counts(hits)
    r = M.christoffersen(hits, min_exceed=5)
    n00, n01, n10, n11 = (int(v) for v in c.reshape(-1))
    pi01, pi11, pi = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / c.sum()
    lr = 2 * ((n00 * math.log(1 - pi01) + n01 * math.log(pi01) + n10 * math.log(1 - pi11) + n11 * math.log(pi11))
              - ((n00 + n10) * math.log(1 - pi) + (n01 + n11) * math.log(pi)))
    assert r["lr"] == pytest.approx(lr, rel=1e-12) and r["pi11"] == pytest.approx(pi11) and r["p_value_lr"] < 1e-6
    assert r["p_value"] == pytest.approx(M.fisher_exact_p(c)) and r["p_value"] < 1e-6
    assert M.christoffersen(np.zeros(500, dtype=bool))["status"] == "insufficient"
    # clustered exceedances at the right unconditional rate: independence is rejected, the rate is not
    rejected, rates, kup = 0, [], 0
    for seed in range(100):
        u, hit = _clustered(seed, 1500)
        assert np.array_equal(M.exceedances(u, 0.05), hit)
        rejected += M.christoffersen(hit)["p_value"] < 0.01
        kup += M.kupiec(hit, 0.05)["p_value"] < 0.01
        rates.append(hit.mean())
    print(f"clustered exceedances (P(hit|hit) = 0.5, rate 5 %, n = 1500): Christoffersen rejects at 1 % in {rejected}/100 "
          f"seeds; mean exceedance rate {np.mean(rates):.4f}; Kupiec rejects at 1 % in {kup}/100")
    assert rejected >= 99 and abs(np.mean(rates) - 0.05) < 0.005
    # independent exceedances: the exact test holds its level
    false = sum(M.christoffersen(M.exceedances(_series(1000 + s, 1500)[0], 0.05))["p_value"] < 0.01 for s in range(400))
    print(f"independent exceedances: Christoffersen rejects at 1 % in {false}/400 seeds")
    assert false <= 10


def test_non_overlapping_label_windows():
    start = np.array([0, 1, 2, 3, 4, 5, 6])
    end = start + 3
    assert M.non_overlapping(start, end).tolist() == [True, False, False, True, False, False, True]
    s = np.array(["a", "b"] * 3 + ["a"])
    keep = M.non_overlapping(start, end, s)
    assert keep.tolist() == [True, True, False, False, True, True, False]
    with pytest.raises(M.MonitorError):
        M.non_overlapping(start, end[:-1])


def test_aci_tracker_only_reports_a_level():
    u, _ = _series(3, 3000)
    a = M.aci_tracker(u)
    assert a["applied"] is False and a["n"] == 3000 and abs(a["level"] - 0.8) < 0.06
    assert abs(a["shadow_coverage"] - 0.8) < 0.01
    # the recursion by hand on a short series
    v = np.array([0.5, 0.95, 0.02, 0.5, 0.5])
    al, lv = 0.2, []
    for x in v:
        lv.append(1 - al)
        al += 0.1 * (0.2 - (0.0 if al / 2 <= x <= 1 - al / 2 else 1.0))
    b = M.aci_tracker(v, target=0.8, gamma=0.1)
    assert b["level"] == pytest.approx(1 - al) and b["level_max"] == pytest.approx(max(lv))
    # forecasts that became too narrow: the level it WOULD use rises well above the target; the fixed interval under-covers
    us, _ = _series(3, 3000, shift_at=1000, factor=1.5)
    s = M.aci_tracker(us)
    print(f"shadow ACI: calibrated level {a['level']:.3f}; after sd x1.5 level {s['level']:.3f} "
          f"(fixed 80 % interval covers {s['nominal_coverage']:.3f}, the shadow intervals {s['shadow_coverage']:.3f})")
    assert s["level"] > 0.9 and s["nominal_coverage"] < 0.72 and abs(s["shadow_coverage"] - 0.8) < 0.02
    assert np.array_equal(us, _series(3, 3000, shift_at=1000, factor=1.5)[0])           # the input is not modified


# ================================================================================================ the report: measured rates
def test_calibrated_series_raise_no_alarm_at_the_stated_rate():
    seeds, any_alarm, by_test = 400, 0, {}
    for seed in range(seeds):
        u, c = _series(seed, 1000)
        rep = M.drift_report(u, c)
        tests = {a["test"] for a in rep["alarms"]}
        any_alarm += bool(tests)
        for t in tests:
            by_test[t] = by_test.get(t, 0) + 1
        assert rep["recommendation"] == (M.REC_NONE if not tests else rep["recommendation"])
        # coverage + 4 Kupiec + the Christoffersen tests with enough exceedances (5 %: always; 1 %: about half) + PIT
        assert 8 <= rep["fixed_tests_run"] <= 10 and rep["per_test_level"] == pytest.approx(0.01 / rep["fixed_tests_run"])
    ph = sum(M.page_hinkley(_series(seed, 2200)[1])["alarm"] for seed in range(seeds))
    print(f"calibrated: any alarm in {any_alarm}/{seeds} seeds at 1000 rows ({by_test}); Page-Hinkley alone in "
          f"{ph}/{seeds} seeds over 2000 tested rows")
    assert any_alarm <= 0.02 * seeds and ph <= 0.01 * seeds
    json.dumps(rep)                                                 # the report is JSON-able as it is


def test_a_variance_shift_alarms_within_the_stated_number_of_rows():
    for factor, within, share in ((1.5, 300, 0.95), (2.0, 100, 0.98)):
        delays, refit, tests = [], 0, {}
        for seed in range(200):
            u, c = _series(seed, 1000, shift_at=500, factor=factor)
            rep = M.drift_report(u, c)
            ph = rep["tests"][M.PH]
            if ph["alarm"] and ph["alarm_index"] >= 500:
                delays.append(ph["alarm_index"] - 500 + 1)
            refit += rep["recommendation"] == M.REC_REFIT
            for t in {a["test"] for a in rep["alarms"]}:
                tests[t] = tests.get(t, 0) + 1
        d = np.array(delays)
        print(f"sd x{factor} after row 500: Page-Hinkley alarm after the change in {d.size}/200 seeds, delay median "
              f"{np.median(d):.0f}, 95 % {np.percentile(d, 95):.0f}, max {d.max()} rows; within {within} rows: "
              f"{(d <= within).sum()}/200; core_refit recommended in {refit}/200; alarms by test {tests}")
        assert (d <= within).sum() >= share * 200 and refit == 200
        assert tests[M.KUPIEC] >= 190 and tests[M.PIT_VARIANCE] >= 190 and tests[M.COVERAGE] >= 190
    # the alarm index points at a row of the caller's arrays, also with unknown standardisers and several cells
    u, c = _series(5, 1000, shift_at=500, factor=2.0)
    c2 = c.copy()
    c2[::7] = np.nan
    cell = np.arange(1000) % 3
    r = M.drift_report(u, c2, cell=cell)
    i = r["tests"][M.PH]["alarm_index"]
    assert r["tests"][M.PH]["alarm"] and 500 <= i < 620 and np.isfinite(c2[i]) and r["tests"][M.PH]["n_scrps"] == 857


def test_clustered_exceedances_recommend_investigation_not_a_refit():
    inv, refit, chris = 0, 0, 0
    for seed in range(100):
        u, _ = _clustered(seed, 1000)
        rep = M.drift_report(u, _crps(np.zeros(1000)) + 0.0 * u)       # a constant sCRPS: the Page-Hinkley test cannot run
        tests = {a["test"] for a in rep["alarms"]}
        chris += M.CHRISTOFFERSEN in tests
        inv += rep["recommendation"] == M.REC_INVESTIGATE
        refit += rep["recommendation"] == M.REC_REFIT
        assert rep["tests"][M.PH]["status"] == "insufficient"
    print(f"clustered exceedances in the report (n = 1000): Christoffersen alarm in {chris}/100 seeds; recommendation "
          f"investigate {inv}, core_refit {refit}")
    assert chris >= 99 and inv >= 80


def test_report_inputs_and_thresholds():
    u, c = _series(1, 600)
    with pytest.raises(M.MonitorError, match="unknown threshold"):
        M.drift_report(u, c, ph_lamda=3.0)
    with pytest.raises(M.MonitorError):
        M.drift_report(u, c[:-1])
    with pytest.raises(M.MonitorError):
        M.drift_report(u, c, independent_only=True)
    few = M.drift_report(u[:50], c[:50])
    assert few["alarms"] == [] and few["tests"] == {} and few["recommendation"] == M.REC_INVESTIGATE
    assert M.drift_report(np.zeros(0))["recommendation"] == M.REC_NONE
    # thresholds are arguments: a stricter Page-Hinkley threshold alarms earlier, a looser family level alarms more
    us, cs = _series(2, 1000, shift_at=500, factor=1.3)
    lo, hi = M.drift_report(us, cs, ph_lambda=8.0), M.drift_report(us, cs, ph_lambda=60.0)
    assert lo["tests"][M.PH]["alarm"] and not hi["tests"][M.PH]["alarm"] and lo["thresholds"]["ph_lambda"] == 8.0
    # overlapping label windows: the independence test uses the non-overlapping rows only
    start = np.arange(600, dtype=np.int64)
    rep = M.drift_report(u, c, label_start=start, label_end=start + 3)
    assert rep["n_non_overlapping"] == 200 and rep["n_used"] == 600
    assert rep["tests"][M.CHRISTOFFERSEN]["lower_0.05"]["n_transitions"] in (0, 199)
    ind = M.drift_report(u, c, label_start=start, label_end=start + 3, independent_only=True)
    assert ind["n_used"] == 200 and ind["tests"][M.PIT_VARIANCE]["n"] == 200


# ================================================================================================ the ledger wrapper
def _ledger(root, name: str, vol, n: int = 420):
    """A live ledger of N(0, SIG^2) one-bar forecasts of two streams whose true volatility is ``vol`` (per bar)."""
    store = _store(n, seed=17, vol=vol, name=name)
    art = _parent(root / f"{name}.rmf", {(0, 1): 1.0})
    clock = Clock(0)
    path = root / f"{name}.sqlite"
    with Ledger(path, clock=clock) as led:
        fs = [_fc(store, art, sid, k, 0, 1, SIG) for k in range(WARM, n - 1) for sid in (SA, SB)]
        fs += [_fc(store, art, SA, k, 0, 1, 5.0 * SIG, tag="other", model_id="another-model") for k in range(WARM, 60)]
        _live_loop(led, clock, store, fs)
    return path, art, store, clock


def test_monitor_reads_one_models_settled_rows_and_changes_nothing(tmp_path):
    n = 420
    path, art, store, clock = _ledger(tmp_path, "calm", np.full(n, SIG))
    before = _dump(path)
    with Ledger(path, clock=clock) as led:
        rep = M.monitor_ledger(led, art.model_id)
        rows = led.settled_rows(model_id=art.model_id)[(0, 1)]
        other = M.monitor_ledger(led, "another-model")
        none = M.monitor_ledger(led, "no-such-model")
        with pytest.raises(M.MonitorError):
            M.monitor_ledger(led, "")
    assert _dump(path) == before                                     # the ledger is only read
    assert rep["model_id"] == art.model_id and rep["evidence"] == CLASS_LIVE and rep["changes_nothing"] is True
    assert rep["n"] == rows["pit"].shape[0] == 2 * (n - 1 - WARM) and rep["alarms"] == [] and rep["recommendation"] == "none"
    assert rep["by_dh"][0]["d"] == 0 and rep["by_dh"][0]["h"] == 1 and rep["by_dh"][0]["n"] == rep["n"]
    assert rep["by_dh"][0]["scrps"] == pytest.approx(float(np.nanmean(rows["scrps"])))
    assert rep["tests"][M.PIT_VARIANCE]["second_moment"] == pytest.approx(float(((rows["pit"] - 0.5) ** 2).mean()))
    assert rep["outcome_span"] == [int(rows["exit_due"].min()), int(rows["exit_due"].max())]
    assert rep["n_non_overlapping"] == rep["n"]                      # one-bar labels issued once per bar do not overlap
    assert other["n"] == 60 - WARM and other["tests"] == {} and other["recommendation"] == M.REC_INVESTIGATE
    assert none["n"] == 0 and none["recommendation"] == M.REC_NONE and none["by_dh"] == []
    # the same ledger read as of an earlier time holds fewer outcomes (reproducible history)
    with Ledger(path, clock=clock) as led:
        early = M.monitor_ledger(led, art.model_id, asof=int(store.data(SA).available[200]))
    assert 0 < early["n"] < rep["n"]
    json.dumps(rep)


def test_monitor_alarms_on_a_ledger_whose_outcomes_became_wider_and_the_script_reports_it(tmp_path, capsys):
    n = 420
    vol = np.where(np.arange(n) < 220, SIG, 1.6 * SIG)
    path, art, store, clock = _ledger(tmp_path, "shift", vol)
    before = _dump(path)
    with Ledger(path, clock=clock) as led:
        rep = M.monitor_ledger(led, art.model_id)
    tests = {a["test"] for a in rep["alarms"]}
    print(f"ledger with sd x1.6 from bar 220 of {n}: alarms {sorted(tests)}; recommendation {rep['recommendation']}; "
          f"shadow level {rep['aci']['level']:.3f}")
    assert rep["recommendation"] == M.REC_REFIT and {M.KUPIEC, M.PIT_VARIANCE} <= tests
    assert rep["tests"][M.PIT_VARIANCE]["direction"] == "too_narrow" and rep["aci"]["level"] > 0.85
    assert _dump(path) == before
    # the script: a JSON report in a new file; exit code 0, or 1 with --fail-on-alarm; 2 for a bad request
    spec = importlib.util.spec_from_file_location("monitor_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    asof = "2023-01-01T00:00:00+00:00"                               # after the last outcome of the hand-made ledger
    out = tmp_path / "rep" / "monitor.json"
    assert mod.main(["--ledger", str(path), "--model-id", art.model_id, "--asof", asof, "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "recommendation: core_refit" in printed and "ALARM" in printed
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    assert on_disk["recommendation"] == "core_refit" and on_disk["model_id"] == art.model_id
    assert {a["test"] for a in on_disk["alarms"]} == tests and on_disk["n"] == rep["n"]
    assert mod.main(["--ledger", str(path), "--model-id", art.model_id, "--asof", asof, "--fail-on-alarm"]) == 1
    assert mod.main(["--ledger", str(path), "--model-id", art.model_id, "--asof", asof, "--json", str(out)]) == 2
    assert mod.main(["--ledger", str(tmp_path / "missing.sqlite"), "--model-id", "x"]) == 2
    # thresholds are arguments of the script
    assert mod.main(["--ledger", str(path), "--model-id", art.model_id, "--asof", asof, "--min-rows", "100000"]) == 0
    assert "nothing was tested" in capsys.readouterr().out
    assert _dump(path) == before
