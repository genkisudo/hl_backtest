"""#2 Intraday mean reversion on 15m bars (event loop).
Entry: closed bar t has |z| > z_entry and ADX < adx_max -> fade at bar t+1 open.
Exit: z crosses z_exit at a bar close -> next open; time stop after N bars -> next open;
hard stop at the price where |z| = z_stop using the latest closed mean/std, checked intrabar."""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine import funding_on_grid
from features import mr_features
from strategies.common import finalize, new_account, window


def run(bars: dict[str, pd.DataFrame], funding: pd.DataFrame | None, p: dict, cfg: dict,
        start: str, end: str, equity: float | None = None) -> dict:
    coins = p["coins"]
    idx = window(bars[coins[0]], start, end).index
    acct = new_account(cfg, equity)
    arr = {}
    for c in coins:
        f = mr_features(bars[c], p).reindex(idx)
        b = bars[c].reindex(idx)
        fd = funding_on_grid(funding[[c]] if funding is not None and c in funding else None, idx, p["bar"])
        arr[c] = dict(o=b["open"].to_numpy(), h=b["high"].to_numpy(), l=b["low"].to_numpy(), c=b["close"].to_numpy(),
                      z=f["z"].to_numpy(), m=f["mean"].to_numpy(), s=f["std"].to_numpy(), adx=f["adx"].to_numpy(),
                      fund=fd.iloc[:, 0].to_numpy() if fd.shape[1] else np.zeros(len(idx)))
    pending: dict[str, int | None] = {c: None for c in coins}
    held: dict[str, int] = {c: 0 for c in coins}

    for i, ts in enumerate(idx):
        for c in coins:
            a = arr[c]
            o, h, l = a["o"][i], a["h"][i], a["l"][i]
            side = pending[c]
            if side is not None:
                pending[c] = None
                if side == 0:
                    if acct.qty(c) != 0:
                        acct.close(c, o, ts, acct.positions[c].meta.get("exit_reason", "exit"))
                else:
                    m, s = a["m"][i - 1], a["s"][i - 1]
                    stop = m - side * p["z_stop"] * s
                    dist = abs(o - stop)
                    if (side > 0 and o > stop) or (side < 0 and o < stop):
                        eq = acct.equity({k: arr[k]["o"][i] for k in coins})
                        qty = acct.cap_qty(c, side * p["risk_per_trade"] * eq / dist, o, eq)
                        acct.trade_to(c, qty, o, ts, "entry", equity=eq)
                        held[c] = 0
            q = acct.qty(c)
            if q != 0:
                # hard stop at |z| = z_stop on the latest closed bar's mean/std
                m, s = a["m"][i - 1], a["s"][i - 1]
                if q > 0:
                    stop = m - p["z_stop"] * s
                    if l <= stop:
                        acct.close(c, min(o, stop), ts, "z_stop")
                else:
                    stop = m + p["z_stop"] * s
                    if h >= stop:
                        acct.close(c, max(o, stop), ts, "z_stop")
        for c in coins:
            if acct.qty(c) != 0:
                acct.apply_funding(c, arr[c]["fund"][i], arr[c]["c"][i])
        acct.record(ts, {c: arr[c]["c"][i] for c in coins}, {c: (arr[c]["l"][i], arr[c]["h"][i]) for c in coins})
        if i == len(idx) - 1:
            break
        for c in coins:
            a = arr[c]
            z, adx = a["z"][i], a["adx"][i]
            q = np.sign(acct.qty(c))
            if q != 0:
                held[c] += 1
                if (q > 0 and z >= p["z_exit"]) or (q < 0 and z <= -p["z_exit"]):
                    pending[c] = 0; acct.positions[c].meta["exit_reason"] = "z_exit"
                elif held[c] >= p["time_stop_bars"]:
                    pending[c] = 0; acct.positions[c].meta["exit_reason"] = "time_stop"
            elif np.isfinite(z) and np.isfinite(adx) and adx < p["adx_max"]:
                if z > p["z_entry"]:
                    pending[c] = -1
                elif z < -p["z_entry"]:
                    pending[c] = 1
    return finalize(acct, {c: arr[c]["c"][-1] for c in coins}, idx[-1])
