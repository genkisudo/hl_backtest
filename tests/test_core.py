import numpy as np
import pandas as pd
import pytest

import features
from engine import Account, funding_on_grid
from prop_rules import simulate_challenge
from strategies import mean_reversion, trend

CFG = {"starting_equity": 100_000, "taker_fee": 0.00045, "slippage_bps": {"default": 0},
       "max_leverage": {"default": 100}, "max_position_usd": {"default": 1e12}}


def synth(n=1500, seed=0, freq="4h"):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.concatenate([[100], c[:-1]])
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.005, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.005, n))
    idx = pd.date_range("2026-01-01", periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "notional": 1.0}, index=idx)


def scramble_after(df, k, seed=1):
    out = df.copy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df) - k - 1) + k + 1
    out.iloc[k + 1:] = df.iloc[perm].to_numpy() * rng.uniform(0.5, 2.0)
    return out


TP = dict(entry_channel=20, exit_channel=10, atr_period=14, atr_mult=2.0, ema_filter=True, ema_period=200)
MP = dict(lookback=50, adx_period=14)


@pytest.mark.parametrize("fn,params", [(features.trend_features, TP), (features.mr_features, MP)])
def test_no_lookahead_features(fn, params):
    df = synth()
    k = 900
    a = fn(df, params).iloc[: k + 1]
    b = fn(scramble_after(df, k), params).iloc[: k + 1]
    pd.testing.assert_frame_equal(a, b)


def test_no_lookahead_momentum_scores():
    rng = np.random.default_rng(3)
    px = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, .03, (120, 8)), 0)), index=pd.date_range("2026-01-01", periods=120, tz="UTC"))
    k = 80
    px2 = px.copy(); px2.iloc[k + 1:] = px2.iloc[k + 1:].to_numpy()[::-1] * 3
    pd.testing.assert_frame_equal(features.momentum_scores(px, 14).iloc[: k + 1], features.momentum_scores(px2, 14).iloc[: k + 1])


@pytest.mark.parametrize("mod,params,freq", [
    (trend, dict(TP, coins=["X"], bar="4h", risk_per_trade=0.0025), "4h"),
    (mean_reversion, dict(MP, coins=["X"], bar="15min", z_entry=2.0, z_exit=0.0, z_stop=4.0, adx_max=40,
                          time_stop_bars=24, risk_per_trade=0.0025), "15min")])
def test_no_lookahead_backtest(mod, params, freq):
    """Scrambling the future must not change any trade or equity point up to the cut."""
    df = synth(freq=freq)
    k = 1000
    cut = df.index[k]
    r1 = mod.run({"X": df}, None, params, CFG, str(df.index[0].date()), str(df.index[-1].date()))
    r2 = mod.run({"X": scramble_after(df, k)}, None, params, CFG, str(df.index[0].date()), str(df.index[-1].date()))
    c1, c2 = r1["curve"].loc[:cut], r2["curve"].loc[:cut]
    pd.testing.assert_frame_equal(c1, c2)
    t1 = r1["trades"][r1["trades"].exit_ts <= cut].reset_index(drop=True)
    t2 = r2["trades"][r2["trades"].exit_ts <= cut].reset_index(drop=True)
    assert len(t1) > 0
    pd.testing.assert_frame_equal(t1, t2)


def test_fee_and_funding_accounting():
    acct = Account(100_000, 0.00045, {"default": 2}, {"default": 10}, {"default": 1e9})
    t = pd.Timestamp("2026-03-02", tz="UTC")
    acct.trade_to("BTC", 1.0, 100_000, t, equity=100_000)
    buy = 100_000 * 1.0002
    assert acct.positions["BTC"].entry_px == pytest.approx(buy)
    # three hourly funding payments, long pays positive rate
    for r, m in [(1e-5, 100_000), (2e-5, 101_000), (-1e-5, 102_000)]:
        acct.apply_funding("BTC", r, m)
    fund = 1.0 + 2.02 - 1.02
    acct.close("BTC", 110_000, t + pd.Timedelta(hours=3), "x")
    sell = 110_000 * 0.9998
    fees = 0.00045 * (buy + sell)
    tr = acct.trades[0]
    assert tr.fees == pytest.approx(fees)
    assert tr.funding == pytest.approx(fund)
    assert tr.gross_pnl == pytest.approx(sell - buy)
    assert tr.net_pnl == pytest.approx(sell - buy - fees - fund)
    assert acct.cash == pytest.approx(100_000 + sell - buy - fees - fund)
    # short receives positive funding
    acct.trade_to("ETH", -2.0, 1000, t, equity=acct.cash)
    acct.apply_funding("ETH", 1e-4, 1000)
    assert acct.positions["ETH"].funding == pytest.approx(-0.2)


def test_partial_reduce_realizes_pnl():
    acct = Account(10_000, 0.0, {"default": 0}, {"default": 10}, {"default": 1e9})
    t = pd.Timestamp("2026-03-02", tz="UTC")
    acct.trade_to("X", 10, 100, t)
    acct.trade_to("X", 4, 110, t)
    assert acct.cash == pytest.approx(10_060)
    acct.close("X", 90, t, "x")
    assert acct.trades[0].gross_pnl == pytest.approx(60 - 40)


def test_funding_grid():
    f = pd.DataFrame({"BTC": [1e-5, 2e-5, 3e-5, 4e-5]}, index=pd.date_range("2026-03-02 01:00", periods=4, freq="h", tz="UTC"))
    g = funding_on_grid(f, pd.date_range("2026-03-02", periods=2, freq="4h", tz="UTC"), "4h")
    assert g["BTC"].iloc[0] == pytest.approx(1e-4)   # 01:00..04:00 belong to the 00:00-04:00 bar
    g15 = funding_on_grid(f, pd.date_range("2026-03-02", periods=8, freq="15min", tz="UTC"), "15min")
    assert g15["BTC"].iloc[3] == pytest.approx(1e-5) and g15["BTC"].iloc[[0, 1, 2, 4]].sum() == 0


RULES = {"phase_targets": [0.10], "daily_loss": 0.03, "max_drawdown": 0.06, "drawdown_type": "static",
         "profit_split": 0.8, "fee": 999}


def curve(vals, lows=None, start="2026-03-01 23:00"):
    idx = pd.date_range(start, periods=len(vals), freq="h", tz="UTC")
    return pd.DataFrame({"equity": vals, "equity_low": lows if lows is not None else vals}, index=idx)


def test_daily_drawdown_breach_exact_bar():
    # day-start equity at 00:00 = 100k. Intraday worst equity 96,900 at 05:00 (-3.1%) -> breach there,
    # even though the bar closes at 98k and the day ends flat.
    vals = [100_000] + [100_000] * 5 + [98_000] + [100_000] * 20
    lows = list(vals); lows[6] = 96_900
    r = simulate_challenge(curve(vals, lows), pd.Timestamp("2026-03-02", tz="UTC"), RULES)
    assert r["breached"] and r["rule"] == "phase1:daily_loss"
    assert r["breach_ts"] == pd.Timestamp("2026-03-02 05:00", tz="UTC")


def test_daily_drawdown_resets_each_day():
    # -2.5% on day 1, -2.5% more on day 2: no single day loses 3% of its own day-start equity -> no breach
    vals = [100_000] + [100_000] * 10 + [97_500] * 14 + [95_100] * 24
    r = simulate_challenge(curve(vals), pd.Timestamp("2026-03-02", tz="UTC"), RULES)
    assert not r["breached"]
    # but measured against the day start, not yesterday's high: day-2 drop from 97.5k to 94.5k = -3.08%
    vals2 = vals[:25] + [94_500] * 24
    r2 = simulate_challenge(curve(vals2), pd.Timestamp("2026-03-02", tz="UTC"), RULES)
    assert r2["breached"] and r2["rule"] in ("phase1:daily_loss", "phase1:max_drawdown")


def test_static_and_trailing_max_drawdown():
    vals = [100_000] + [99_000, 97_000, 95_500, 94_000] * 1 + [94_000] * 10
    # spread over days so the daily limit isn't the binding rule
    idx = pd.date_range("2026-03-01 23:00", periods=len(vals), freq="D", tz="UTC")
    c = pd.DataFrame({"equity": vals, "equity_low": vals}, index=idx)
    r = simulate_challenge(c, pd.Timestamp("2026-03-02", tz="UTC"), RULES)
    assert r["rule"] == "phase1:max_drawdown" and r["breach_ts"] == idx[4]
    trailing = dict(RULES, daily_loss=0.05, max_drawdown=0.08, drawdown_type="trailing", phase_targets=[0.05, 0.10])
    vals = [100_000, 103_000, 99_000, 96_000, 94_900]   # floor rises to 95,000 after the 103k peak; daily moves < 5%
    idx = pd.date_range("2026-03-01 23:00", periods=5, freq="D", tz="UTC")
    c = pd.DataFrame({"equity": vals, "equity_low": vals}, index=idx)
    r = simulate_challenge(c, pd.Timestamp("2026-03-02", tz="UTC"), trailing)
    assert r["rule"] == "phase1:max_drawdown" and r["breach_ts"] == idx[4]


def test_pass_target():
    vals = [100_000] + list(np.linspace(100_000, 111_000, 30)) + [111_000] * 800
    r = simulate_challenge(curve(vals), pd.Timestamp("2026-03-02", tz="UTC"), RULES, funded_days=30)
    assert r["passed"] and not r["breached"]
