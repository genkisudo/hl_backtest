from __future__ import annotations

import pandas as pd

from engine import Account


def new_account(cfg: dict, equity: float | None = None) -> Account:
    return Account(equity or cfg["starting_equity"], cfg["taker_fee"], cfg["slippage_bps"],
                   cfg["max_leverage"], cfg["max_position_usd"])


def window(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df.loc[(df.index >= pd.Timestamp(start, tz="UTC")) & (df.index < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))]


def finalize(acct: Account, marks: dict[str, float], ts) -> dict:
    """Close everything at the end of the window and replace the last curve point with post-cost equity."""
    for c in list(acct.positions):
        acct.close(c, marks[c], ts, "end_of_test")
    if acct.curve:
        t, _, lo, _ = acct.curve[-1]
        acct.curve[-1] = (t, acct.cash, min(lo, acct.cash), 0.0)
    return acct.results()
