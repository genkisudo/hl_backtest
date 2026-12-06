"""Build every bar set the strategies need from the cached 15m candles + funding."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

import data

ROOT = Path(__file__).resolve().parent


def config() -> dict:
    return yaml.safe_load(open(ROOT / "config.yaml"))


@lru_cache(maxsize=1)
def bundle() -> dict:
    cfg = config()
    c15 = data.load_candles_15m(cfg["data_start"], cfg["oos_end"])
    f = ROOT / "cache" / "panels_1h.pkl"
    if f.exists():
        h1 = pd.read_pickle(f)
    else:
        h1 = data.panels(c15, "1h"); pd.to_pickle(h1, f)
    daily_close = h1["close"].resample("1D").last()
    daily_close = daily_close.where(h1["notional"].resample("1D").sum().cumsum() > 0)   # NaN before first trade
    daily_notional = h1["notional"].resample("1D").sum()
    bars = {"15min": {}, "4h": {}}
    for c in ("BTC", "ETH"):
        bars["15min"][c] = data.resample(c15, c, "15min")
        bars["4h"][c] = data.resample(c15, c, "4h")
    # funding for BTC/ETH + every coin that is ever in the momentum universe (any lookback in the grid)
    from strategies.momentum import universe
    m = cfg["momentum"]
    uni = universe(daily_notional, daily_close, m)
    coins = sorted(set(uni.columns[uni.any()]) | {"BTC", "ETH"})
    funding = data.load_funding(coins, cfg["data_start"], cfg["oos_end"])
    return dict(cfg=cfg, h1=h1, daily_close=daily_close, daily_notional=daily_notional, bars=bars, funding=funding)
