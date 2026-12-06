"""#3 Cross-sectional momentum, market neutral. Hourly event loop for stops/funding; daily rebalance at 00:00 UTC
using only days that have fully closed (signal row D-1 -> trade at the open of day D's first hour)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine import funding_on_grid
from features import daily_vol, momentum_scores
from strategies.common import finalize, new_account, window


def universe(daily_notional: pd.DataFrame, daily_close: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Boolean (day x coin): top-N by trailing volume_window_days notional through day D (inclusive).
    Point in time: only coins trading on D, with >= min_history_days of history. Delisted coins drop out
    naturally once they stop trading, so there is no survivorship bias."""
    vol = daily_notional.rolling(p["volume_window_days"], min_periods=1).sum()
    hist = daily_close.notna().cumsum()
    elig = daily_close.notna() & (hist >= p["min_history_days"]) & (daily_notional > 0)
    rank = vol.where(elig).rank(axis=1, ascending=False, method="first")
    return rank <= p["universe_size"]


def target_weights(day: pd.Timestamp, uni: pd.DataFrame, score: pd.DataFrame, dvol: pd.DataFrame, p: dict) -> dict[str, float]:
    u = uni.loc[day]
    s = score.loc[day][u].dropna()
    v = dvol.loc[day].reindex(s.index)
    s = s[v > 0]
    if len(s) < p["n_long"] + p["n_short"]:
        return {}
    s = s.sort_values()
    longs, shorts = s.index[-p["n_long"]:], s.index[: p["n_short"]]
    w = {}
    for names, sign in ((longs, 1), (shorts, -1)):
        iv = 1 / dvol.loc[day, names]
        ww = iv / iv.sum() * p["gross_exposure"] / 2
        for c in names:
            w[c] = sign * min(ww[c], p["max_weight"])   # cap; excess is NOT redistributed
    return w


def run(h1: dict[str, pd.DataFrame], daily_close: pd.DataFrame, daily_notional: pd.DataFrame,
        funding: pd.DataFrame | None, p: dict, cfg: dict, start: str, end: str, equity: float | None = None) -> dict:
    # ---- optional risk/profit overlays (all off by default -> original behaviour) ----
    lookbacks = p.get("lookbacks") or [p["lookback_days"]]        # average scores across several lookbacks
    vol_target = p.get("vol_target_daily")                         # e.g. 0.01 -> scale book to ~1% daily vol
    vol_win = p.get("vol_target_window", 20)
    day_stop = p.get("day_stop")                                   # e.g. 0.02 -> flatten when day loss hits 2%
    band = p.get("rebalance_band", 0.0)                            # skip trades whose weight change < band
    O, H, L, C = (h1[k] for k in ("open", "high", "low", "close"))
    idx = window(C, start, end).index
    O, H, L, C = (x.reindex(idx) for x in (O, H, L, C))
    fund = funding_on_grid(funding, idx, "1h") if funding is not None else None
    uni = universe(daily_notional, daily_close, p)
    score = sum(momentum_scores(daily_close, lb) for lb in lookbacks) / len(lookbacks)
    lr = np.log(daily_close).diff()
    dvol = daily_vol(daily_close, p["lookback_days"])
    acct = new_account(cfg, equity)
    stops: dict[str, float] = {}
    last_close: dict[str, float] = {}
    first_day = idx[0].normalize()
    O_, H_, L_, C_ = (x.to_numpy() for x in (O, H, L, C))
    N_ = h1["notional"].reindex(index=idx, columns=C.columns).fillna(0).to_numpy()
    col = {c: j for j, c in enumerate(C.columns)}
    weights_log = []
    day_start_eq, halted, force_rebal = None, False, False

    for i, ts in enumerate(idx):
        # mark: last traded close for each held coin (delisted coins keep their final price)
        for c in list(acct.positions):
            if np.isfinite(C_[i, col[c]]):
                last_close[c] = C_[i, col[c]]
        # 1) rebalance at 00:00 using the previous (closed) day
        days_in = (ts.normalize() - first_day).days
        if ts.hour == 0:
            day_start_eq = acct.equity({c: last_close[c] for c in acct.positions})
            if halted:
                halted, force_rebal = False, True
        if ts.hour == 0 and (days_in % p["rebalance_days"] == 0 or force_rebal):
            force_rebal = False
            prev = ts.normalize() - pd.Timedelta(days=1)
            w = target_weights(prev, uni, score, dvol, p) if prev in uni.index else {}
            if w and vol_target:
                # causal: realised vol of today's target book over the trailing window ending at the closed day
                hist = lr.loc[:prev, list(w)].iloc[-vol_win:].fillna(0)
                pv = float((hist * pd.Series(w)).sum(axis=1).std())
                if pv > 0:
                    k = min(1.0, vol_target / pv)
                    w = {c: x * k for c, x in w.items()}
            weights_log.append((ts, w))
            marks = {c: (O_[i, col[c]] if np.isfinite(O_[i, col[c]]) else last_close[c]) for c in acct.positions}
            eq = acct.equity(marks)
            if band > 0:
                cur = {c: acct.qty(c) * marks[c] / eq for c in acct.positions}
                w = {c: (cur[c] if c in cur and abs(x - cur[c]) < band and np.sign(x) == np.sign(cur[c]) else x)
                     for c, x in w.items()}
            for c in list(acct.positions):
                if c not in w:
                    acct.trade_to(c, 0.0, marks[c], ts, "rebalance_out")
                    stops.pop(c, None)
            for c, wt in w.items():
                o = O_[i, col[c]]
                if not np.isfinite(o):
                    continue
                if band > 0 and c in acct.positions and abs(wt - acct.qty(c) * marks[c] / eq) < 1e-12:
                    continue   # inside the no-trade band: keep the position (and its stop) as is
                tgt = acct.cap_qty(c, wt * eq / o, o, eq)
                acct.trade_to(c, tgt, o, ts, "rebalance", equity=eq)
                pos = acct.positions[c]
                stops[c] = pos.entry_px * (1 - np.sign(tgt) * p["stop_loss"])
                last_close[c] = o
        # 2) per-position stop at -stop_loss from average entry (intrabar; gap fills at open)
        for c in list(acct.positions):
            j = col[c]
            o, h, l = O_[i, j], H_[i, j], L_[i, j]
            if not np.isfinite(o):
                continue
            q = acct.qty(c)
            if q > 0 and l <= stops[c]:
                acct.close(c, min(o, stops[c]), ts, "stop"); stops.pop(c)
            elif q < 0 and h >= stops[c]:
                acct.close(c, max(o, stops[c]), ts, "stop"); stops.pop(c)
        # 3) stale (no trades for 24h, e.g. delisted): exit at the last traded price. Causal: uses only the past.
        for c in list(acct.positions):
            if i >= 24 and N_[i - 23:i + 1, col[c]].sum() == 0:
                acct.close(c, last_close[c], ts, "stale"); stops.pop(c, None)
        # 3b) daily kill switch: if the worst intrabar equity today breaches day_stop, flatten at each coin's
        #     worst price of the bar (conservative: real stop orders would fill nearer the threshold) and stay flat
        #     until 00:00 UTC, then re-enter at the next rebalance (forced).
        if day_stop and acct.positions and day_start_eq:
            wpx = {c: (np.nan_to_num(L_[i, col[c]], nan=last_close[c]) if acct.qty(c) > 0
                       else np.nan_to_num(H_[i, col[c]], nan=last_close[c])) for c in acct.positions}
            if acct.equity(wpx) <= day_start_eq * (1 - day_stop):
                for c in list(acct.positions):
                    acct.close(c, wpx[c], ts, "day_stop"); stops.pop(c, None)
                halted = True
        # 4) hourly funding on open positions
        for c in list(acct.positions):
            r = fund[c].iloc[i] if fund is not None and c in fund.columns else 0.0
            acct.apply_funding(c, r, last_close[c])
        marks = {c: last_close[c] for c in acct.positions}
        worst = {c: (np.nan_to_num(L_[i, col[c]], nan=last_close[c]), np.nan_to_num(H_[i, col[c]], nan=last_close[c]))
                 for c in acct.positions}
        acct.record(ts, marks, worst)
    res = finalize(acct, {c: last_close[c] for c in acct.positions}, idx[-1])
    res["weights"] = weights_log
    return res
