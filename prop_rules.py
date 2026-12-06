"""Prop-firm challenge simulation on a mark-to-market equity curve (Propr rules, configurable)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _phase(close: np.ndarray, low: np.ndarray, day_id: np.ndarray, rules: dict, initial: float, target: float | None):
    """Run one account phase on equity paths already scaled so close[-1 before start] == initial.
    Returns (event, index): event in {'pass','daily_loss','max_drawdown',None}.
    Order within a bar: breach (using the bar's worst equity) is checked before the target (bar close)."""
    n = len(close)
    prev_close = np.concatenate([[initial], close[:-1]])
    # day-start equity = equity at 00:00 UTC = close of the last bar of the previous day
    new_day = np.concatenate([[True], day_id[1:] != day_id[:-1]])
    ds = np.where(new_day, prev_close, np.nan)
    ds = pd.Series(ds).ffill().to_numpy()
    daily_floor = ds * (1 - rules["daily_loss"])
    if rules["drawdown_type"] == "static":
        dd_floor = np.full(n, initial * (1 - rules["max_drawdown"]))
    else:  # trailing: floor = running peak (through previous bar) - mdd*initial, never above initial
        peak = np.maximum.accumulate(np.concatenate([[initial], close[:-1]]))
        dd_floor = np.minimum(peak - rules["max_drawdown"] * initial, initial)
    b_daily = low <= daily_floor
    b_dd = low <= dd_floor
    hit = target is not None
    p = close >= initial * (1 + target) if hit else np.zeros(n, bool)
    first = lambda m: int(np.argmax(m)) if m.any() else n
    i_d, i_m, i_p = first(b_daily), first(b_dd), first(p)
    i_b = min(i_d, i_m)
    if i_b < n and i_b <= i_p:
        return ("daily_loss" if i_d == i_b else "max_drawdown"), i_b
    if i_p < n:
        return "pass", i_p
    return None, n


def simulate_challenge(curve: pd.DataFrame, start: pd.Timestamp, rules: dict, initial: float = 100_000.0,
                       funded_days: int = 30) -> dict:
    """Start a fresh challenge at `start` (00:00 UTC) using the strategy's equity returns from there.
    Sizing in every strategy is % of equity, so returns scale to any account size."""
    c = curve.loc[curve.index >= start]
    before = curve.loc[curve.index < start, "equity"]
    e0 = before.iloc[-1] if len(before) else c["equity"].iloc[0]
    ts = c.index
    close = c["equity"].to_numpy() / e0 * initial
    low = c["equity_low"].to_numpy() / e0 * initial
    day_id = np.asarray((ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(days=1))  # unit-agnostic
    out = {"start": start, "passed": False, "breached": False, "rule": None, "breach_ts": None,
           "pass_ts": None, "days_to_pass": None, "payout": 0.0, "phases_passed": 0}
    i0 = 0
    for k, tgt in enumerate(rules["phase_targets"]):
        ev, i = _phase(close[i0:], low[i0:], day_id[i0:], rules, initial, tgt)
        if ev is None:
            return out
        if ev != "pass":
            out.update(breached=True, rule=f"phase{k+1}:{ev}", breach_ts=ts[i0 + i])
            return out
        out["phases_passed"] = k + 1
        j = i0 + i
        # next phase / funded account starts fresh at the initial balance from the next bar
        scale = initial / close[j]
        close, low = close * scale, low * scale
        i0 = j + 1
        if i0 >= len(close):
            break
    out.update(passed=True, pass_ts=ts[min(i0 - 1, len(ts) - 1)],
               days_to_pass=(ts[min(i0 - 1, len(ts) - 1)] - start).total_seconds() / 86400)
    # funded phase: same loss rules, no target, payout = split * profit at the horizon (0 if breached)
    end = out["pass_ts"] + pd.Timedelta(days=funded_days)
    m = (ts[i0:] <= end) if i0 < len(ts) else np.zeros(0, bool)
    fc, fl, fd = close[i0:][m], low[i0:][m], day_id[i0:][m]
    if len(fc) and (ts[i0:][m][-1] >= end - pd.Timedelta(hours=1)):
        ev, i = _phase(fc, fl, fd, rules, initial, None)
        out["funded_breached"] = ev is not None
        out["payout"] = 0.0 if ev else rules["profit_split"] * max(0.0, fc[-1] - initial)
        out["funded_complete"] = True
    else:
        out["funded_complete"] = False
    return out


def rolling_challenges(curve: pd.DataFrame, rules: dict, initial: float, funded_days: int) -> pd.DataFrame:
    """A fresh challenge starting at every 00:00 UTC in the curve (historical paths, no resampling)."""
    days = curve.index.normalize().unique()[1:]
    return pd.DataFrame([simulate_challenge(curve, d, rules, initial, funded_days) for d in days])


def first_breach(curve: pd.DataFrame, rules: dict, initial: float) -> dict:
    """Single challenge from the first bar of the curve; reports the exact breach bar if any."""
    return simulate_challenge(curve, curve.index[0], rules, initial, funded_days=30)
