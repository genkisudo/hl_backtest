"""Monte Carlo prop-challenge simulation.

Resampling unit = one UTC day of strategy P&L, stored as (close return, worst intraday equity / day-start).
Daily units keep the information the rules need (intraday daily-loss breaches), and work for
portfolio strategies where many trades overlap, which a plain trade-P&L shuffle would misrepresent.
Two modes:
  * shuffle   - random permutation of the historical days (each day used once), random start offset
  * bootstrap - stationary block bootstrap (mean block length block_days) with replacement,
                each path starting at a random historical date
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_units(curve: pd.DataFrame) -> pd.DataFrame:
    eq = curve["equity"]
    day = curve.index.normalize()
    start = eq.groupby(day).first()
    prev_close = eq.groupby(day).last().shift(1)
    ds = prev_close.fillna(start)                    # equity at 00:00
    close = eq.groupby(day).last()
    low = curve["equity_low"].groupby(day).min()
    return pd.DataFrame({"ret": close / ds - 1, "low": low / ds - 1})


def _paths(units: pd.DataFrame, n_sims: int, n_days: int, mode: str, block: int, rng) -> tuple[np.ndarray, np.ndarray]:
    r, lo = units["ret"].to_numpy(), units["low"].to_numpy()
    n = len(r)
    if mode == "shuffle":
        idx = np.stack([np.roll(rng.permutation(n), rng.integers(n)) for _ in range(n_sims)])
        reps = int(np.ceil(n_days / n))
        idx = np.concatenate([idx] + [np.stack([rng.permutation(n) for _ in range(n_sims)]) for _ in range(reps - 1)], axis=1)[:, :n_days]
    else:
        idx = np.empty((n_sims, n_days), dtype=int)
        idx[:, 0] = rng.integers(n, size=n_sims)
        new_block = rng.random((n_sims, n_days)) < 1 / block
        jump = rng.integers(n, size=(n_sims, n_days))
        for t in range(1, n_days):
            idx[:, t] = np.where(new_block[:, t], jump[:, t], (idx[:, t - 1] + 1) % n)
    return r[idx], lo[idx]


def _run_rules(r: np.ndarray, lo: np.ndarray, rules: dict, funded_days: int):
    """Daily-resolution rule engine over (sims x days). Targets are checked on the day's close."""
    S, D = r.shape
    passed_day = np.full(S, -1)
    breach = np.zeros(S, bool)
    payout = np.zeros(S)
    for s in range(S):
        eq, peak, d, phase = 1.0, 1.0, 0, 0
        targets = rules["phase_targets"]
        while d < D:
            day_lo = eq * (1 + lo[s, d])
            floor = (1 - rules["max_drawdown"]) if rules["drawdown_type"] == "static" else min(peak - rules["max_drawdown"], 1.0)
            if day_lo <= eq * (1 - rules["daily_loss"]) or day_lo <= floor:
                if phase < len(targets):
                    breach[s] = True
                break
            eq *= 1 + r[s, d]
            peak = max(peak, eq)
            d += 1
            if phase < len(targets) and eq >= 1 + targets[phase]:
                phase += 1
                eq, peak = 1.0, 1.0
                if phase == len(targets):
                    passed_day[s] = d
                    end = d + funded_days
                    if end > D:
                        break
                    ok = True
                    for dd in range(d, end):
                        day_lo = eq * (1 + lo[s, dd])
                        floor = (1 - rules["max_drawdown"]) if rules["drawdown_type"] == "static" else min(peak - rules["max_drawdown"], 1.0)
                        if day_lo <= eq * (1 - rules["daily_loss"]) or day_lo <= floor:
                            ok = False
                            break
                        eq *= 1 + r[s, dd]
                        peak = max(peak, eq)
                    payout[s] = rules["profit_split"] * max(0.0, eq - 1) if ok else 0.0
                    break
    return passed_day, breach, payout


def simulate(curve: pd.DataFrame, rules: dict, initial: float, mc: dict, funded_days: int, mode: str) -> dict:
    rng = np.random.default_rng(mc["seed"])
    units = daily_units(curve)
    n_days = mc["max_challenge_days"] + funded_days
    r, lo = _paths(units, mc["n_sims"], n_days, mode, mc["block_days"], rng)
    passed_day, breach, payout = _run_rules(r, lo, rules, funded_days)
    passed = passed_day >= 0
    pass_rate = passed.mean()
    exp_payout = payout[passed].mean() * initial if passed.any() else 0.0
    return {
        "mode": mode,
        "pass_prob": pass_rate,
        "breach_prob": breach.mean(),
        "unresolved_prob": 1 - pass_rate - breach.mean(),
        "median_days_to_pass": float(np.median(passed_day[passed])) if passed.any() else np.nan,
        "exp_payout_if_pass": exp_payout,
        "ev": pass_rate * exp_payout - rules["fee"],
        "n_days_sampled": len(units),
    }
