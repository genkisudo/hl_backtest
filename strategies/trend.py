"""#1 Trend breakout (event loop). Signals on bar t close -> orders at bar t+1 open; trailing stops intrabar."""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine import funding_on_grid
from features import trend_features
from strategies.common import finalize, new_account, window


def run(bars: dict[str, pd.DataFrame], funding: pd.DataFrame | None, p: dict, cfg: dict,
        start: str, end: str, equity: float | None = None) -> dict:
    coins = p["coins"]
    feats = {c: trend_features(bars[c], p) for c in coins}
    idx = window(bars[coins[0]], start, end).index
    fund = {c: funding_on_grid(funding[[c]] if funding is not None and c in funding else None, idx, p["bar"]) for c in coins}
    acct = new_account(cfg, equity)
    pending: dict[str, int | None] = {c: None for c in coins}   # target side for next open: +1/-1/0
    stops: dict[str, float] = {}
    extreme: dict[str, float] = {}
    O = {c: bars[c]["open"].reindex(idx).to_numpy() for c in coins}
    H = {c: bars[c]["high"].reindex(idx).to_numpy() for c in coins}
    L = {c: bars[c]["low"].reindex(idx).to_numpy() for c in coins}
    C = {c: bars[c]["close"].reindex(idx).to_numpy() for c in coins}
    F = {c: feats[c].reindex(idx) for c in coins}
    A = {c: F[c]["atr"].to_numpy() for c in coins}

    for i, ts in enumerate(idx):
        for c in coins:
            o, h, l, cl = O[c][i], H[c][i], L[c][i], C[c][i]
            # 1) execute orders decided at the previous bar's close, at this bar's open
            side = pending[c]
            if side is not None:
                pending[c] = None
                cur = np.sign(acct.qty(c))
                if side == 0 and cur != 0:
                    acct.close(c, o, ts, "channel_exit")
                elif side != 0 and side != cur:
                    if cur != 0:
                        acct.close(c, o, ts, "reverse")
                    a = A[c][i - 1]
                    eq = acct.equity({k: O[k][i] for k in coins})
                    qty = side * p["risk_per_trade"] * eq / (p["atr_mult"] * a)
                    qty = acct.cap_qty(c, qty, o, eq)
                    acct.trade_to(c, qty, o, ts, "entry", equity=eq)
                    extreme[c] = o
                    stops[c] = o - side * p["atr_mult"] * a
            # 2) trailing stop, intrabar (gap through the stop fills at the open)
            q = acct.qty(c)
            if q > 0 and l <= stops[c]:
                acct.close(c, min(o, stops[c]), ts, "atr_stop")
            elif q < 0 and h >= stops[c]:
                acct.close(c, max(o, stops[c]), ts, "atr_stop")
        # 3) funding paid during this bar on positions still open, at the bar close mark
        for c in coins:
            if acct.qty(c) != 0:
                r = fund[c].iloc[i, 0] if fund[c].shape[1] else 0.0
                acct.apply_funding(c, r, C[c][i])
        acct.record(ts, {c: C[c][i] for c in coins}, {c: (L[c][i], H[c][i]) for c in coins})
        # 4) end of bar: update trailing stops and decide next-bar orders from closed-bar signals
        for c in coins:
            f = F[c].iloc[i]
            q = np.sign(acct.qty(c))
            if q != 0:
                extreme[c] = max(extreme[c], H[c][i]) if q > 0 else min(extreme[c], L[c][i])
                new = extreme[c] - q * p["atr_mult"] * f["atr"]
                stops[c] = max(stops[c], new) if q > 0 else min(stops[c], new)
            if not np.isfinite(f["atr"]) or i == len(idx) - 1:
                continue
            if f["long_sig"] and q <= 0:
                pending[c] = 1
            elif f["short_sig"] and q >= 0:
                pending[c] = -1
            elif (q > 0 and f["exit_long"]) or (q < 0 and f["exit_short"]):
                pending[c] = 0
    return finalize(acct, {c: C[c][-1] for c in coins}, idx[-1])
