"""Indicators. Every value at row t uses data up to and including bar t's close only.
Strategies act on row t's values at bar t+1's open, which is the 'shift by one' rule."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wilder(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return wilder(tr, n)


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up, dn = df["high"].diff(), -df["low"].diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi, ndi = 100 * wilder(pdm, n) / a, 100 * wilder(ndm, n) / a
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return wilder(dx, n)


def prior_high(df: pd.DataFrame, n: int) -> pd.Series:
    """Highest high of the n bars BEFORE t (excludes bar t)."""
    return df["high"].rolling(n, min_periods=n).max().shift(1)


def prior_low(df: pd.DataFrame, n: int) -> pd.Series:
    return df["low"].rolling(n, min_periods=n).min().shift(1)


def zscore(close: pd.Series, n: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    m = close.rolling(n, min_periods=n).mean()
    s = close.rolling(n, min_periods=n).std(ddof=0)
    return (close - m) / s, m, s


def trend_features(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["hi_entry"] = prior_high(df, p["entry_channel"])
    out["lo_entry"] = prior_low(df, p["entry_channel"])
    out["hi_exit"] = prior_high(df, p["exit_channel"])
    out["lo_exit"] = prior_low(df, p["exit_channel"])
    out["atr"] = atr(df, p["atr_period"])
    out["ema"] = ema(df["close"], p["ema_period"])
    c = df["close"]
    ok_long = c > out["ema"] if p["ema_filter"] else True
    ok_short = c < out["ema"] if p["ema_filter"] else True
    out["long_sig"] = (c > out["hi_entry"]) & ok_long
    out["short_sig"] = (c < out["lo_entry"]) & ok_short
    out["exit_long"] = c < out["lo_exit"]
    out["exit_short"] = c > out["hi_exit"]
    return out


def mr_features(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    z, m, s = zscore(df["close"], p["lookback"])
    out = pd.DataFrame({"z": z, "mean": m, "std": s, "adx": adx(df, p["adx_period"])}, index=df.index)
    return out


def momentum_scores(daily_close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Row D = score using closes through day D (closed). Applied at day D+1 00:00 open."""
    ret = daily_close / daily_close.shift(lookback) - 1
    lr = np.log(daily_close).diff()
    vol = lr.rolling(lookback, min_periods=lookback).std() * np.sqrt(lookback)
    return ret / vol


def daily_vol(daily_close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    return np.log(daily_close).diff().rolling(lookback, min_periods=lookback).std()
