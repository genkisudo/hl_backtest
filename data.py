"""ClickHouse pulls (aggregated in SQL) + Hyperliquid funding history, cached to parquet."""
from __future__ import annotations

import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

# Perp trade fills only. Spot ('@N', 'X/USDC'), outcome ('#N') and HIP-3 builder dexes ('dex:COIN')
# are excluded. Each match appears twice (both sides) and the table is a ReplacingMergeTree that can
# hold unmerged duplicates, so we collapse to one row per (fill_id, coin) before aggregating.
CANDLE_SQL = """
SELECT coin,
       toStartOfFifteenMinutes(t)          AS ts,
       argMin(px, (t, fid))                AS open,
       max(px)                             AS high,
       min(px)                             AS low,
       argMax(px, (t, fid))                AS close,
       sum(px * sz)                        AS notional,
       count()                             AS n_trades
FROM (
    SELECT fill_id AS fid, coin, min(utc_fill_dttm) AS t, any(price) AS px, max(size) AS sz
    FROM raw_node_fills_by_block
    WHERE utc_fill_dt >= %(a)s AND utc_fill_dt <= %(b)s          -- partition pruning first
      AND (fill_type LIKE '%%Long%%' OR fill_type LIKE '%%Short%%')
      AND position(coin, ':') = 0 AND NOT startsWith(coin, '@')
      AND NOT startsWith(coin, '#') AND position(coin, '/') = 0
    GROUP BY fid, coin
)
GROUP BY coin, ts
"""


def _client():
    import clickhouse_connect

    env = ROOT.parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))
    port = int(os.environ["CLICKHOUSE_PORT"])
    return clickhouse_connect.get_client(
        host=os.environ["CLICKHOUSE_HOST"], port=port,
        username=os.environ["CLICKHOUSE_USER"], password=os.environ["CLICKHOUSE_PASSWORD"],
        database=os.environ["CLICKHOUSE_DATABASE"], secure=port in (8443, 9440),
        send_receive_timeout=1800,
    )


def load_candles_15m(start: str, end: str) -> pd.DataFrame:
    """15m OHLCV for every core perp, pulled week by week and cached per week."""
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    parts, client = [], None
    while d0 <= d1:
        we = min(d0 + timedelta(days=6), d1)
        f = CACHE / f"c15_{d0}_{we}.parquet"
        if not f.exists():
            client = client or _client()
            t = time.time()
            df = client.query_df(CANDLE_SQL, parameters={"a": d0, "b": we})
            df.to_parquet(f)
            print(f"  pulled {d0}..{we}: {len(df):,} rows in {time.time()-t:.0f}s", flush=True)
        parts.append(pd.read_parquet(f))
        d0 = we + timedelta(days=1)
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.drop_duplicates(["coin", "ts"]).sort_values(["coin", "ts"]).reset_index(drop=True)
    return df


def resample(c15: pd.DataFrame, coin: str, rule: str) -> pd.DataFrame:
    """Resample one coin's 15m bars to `rule`. Bars are labelled by their open time; empty bars
    (no trades) are forward-filled flat at the previous close with zero volume."""
    x = c15[c15.coin == coin].set_index("ts").sort_index()
    full = pd.date_range(x.index[0].floor(rule), x.index[-1], freq="15min", tz="UTC")
    x = x.reindex(full)
    x["close"] = x["close"].ffill()
    for k in ("open", "high", "low"):
        x[k] = x[k].fillna(x["close"])
    x[["notional", "n_trades"]] = x[["notional", "n_trades"]].fillna(0)
    out = x.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "notional": "sum", "n_trades": "sum"})
    return out.dropna(subset=["close"])


def panels(c15: pd.DataFrame, rule: str) -> dict[str, pd.DataFrame]:
    """Wide (time x coin) OHLC + notional at `rule`. Bars with no trades are flat at the previous close
    (forward fill from the past only); NaN before a coin's first trade."""
    x = c15.set_index("ts")
    g = x.groupby("coin")
    out = {k: g[k].resample(rule, label="left", closed="left").agg(a).unstack(0)
           for k, a in (("open", "first"), ("high", "max"), ("low", "min"), ("close", "last"), ("notional", "sum"))}
    full = pd.date_range(out["close"].index.min(), out["close"].index.max(), freq=rule, tz="UTC")
    out = {k: v.reindex(full) for k, v in out.items()}
    out["close"] = out["close"].ffill()
    for k in ("open", "high", "low"):
        out[k] = out[k].fillna(out["close"])
    out["notional"] = out["notional"].fillna(0.0)
    return out


HL_INFO = "https://api.hyperliquid.xyz/info"


def load_funding(coins: list[str], start: str, end: str) -> pd.DataFrame:
    """Hourly funding rates (fraction per hour, paid by longs when positive) from Hyperliquid's
    public API. ClickHouse has no funding history for this period. Cached per coin."""
    t0 = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    t_end = int((datetime.fromisoformat(end).replace(tzinfo=timezone.utc) + timedelta(days=1)).timestamp() * 1000)
    out = []
    for coin in coins:
        f = CACHE / f"funding_{coin}_{start}_{end}.parquet"
        if not f.exists():
            rows, t = [], t0
            while t < t_end:
                for attempt in range(6):
                    r = requests.post(HL_INFO, json={"type": "fundingHistory", "coin": coin, "startTime": t, "endTime": t_end}, timeout=30)
                    if r.status_code == 200:
                        break
                    time.sleep(2 ** attempt)
                r.raise_for_status()
                batch = r.json()
                if not batch:
                    break
                rows += batch
                t = batch[-1]["time"] + 1
                time.sleep(0.25)
            df = pd.DataFrame(rows, columns=["coin", "fundingRate", "premium", "time"])
            df.to_parquet(f)
        out.append(pd.read_parquet(f))
    df = pd.concat(out, ignore_index=True)
    df["ts"] = pd.to_datetime(df["time"], unit="ms", utc=True).dt.floor("h")
    df["rate"] = df["fundingRate"].astype(float)
    return df.drop_duplicates(["coin", "ts"]).pivot(index="ts", columns="coin", values="rate").sort_index()
