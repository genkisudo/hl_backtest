"""Account accounting: fills with slippage + taker fees, hourly funding, mark-to-market equity."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Position:
    coin: str
    qty: float                 # signed: >0 long
    entry_px: float            # average entry fill price
    entry_ts: pd.Timestamp
    equity_at_entry: float
    fees: float = 0.0
    funding: float = 0.0
    realized: float = 0.0      # price PnL realized by partial reductions
    meta: dict = field(default_factory=dict)


@dataclass
class Trade:
    coin: str
    side: str
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    entry_px: float
    exit_px: float
    qty: float
    gross_pnl: float
    fees: float
    funding: float
    net_pnl: float
    equity_at_entry: float
    reason: str


class Account:
    def __init__(self, equity: float, fee: float, slippage_bps: dict, max_leverage: dict, max_position_usd: dict):
        self.cash = equity          # initial + realized price PnL - fees - funding
        self.fee = fee
        self.slip = slippage_bps
        self.max_lev = max_leverage
        self.max_pos = max_position_usd
        self.positions: dict[str, Position] = {}
        self.trades: list[Trade] = []
        self.fees_paid = 0.0
        self.funding_paid = 0.0
        self.curve: list[tuple] = []   # (ts, equity_close, equity_worst)

    # ---- helpers
    def _get(self, d: dict, coin: str) -> float:
        return d.get(coin, d["default"])

    def fill_price(self, coin: str, ref_px: float, direction: int) -> float:
        """direction +1 buy, -1 sell. Slippage always moves price against us."""
        return ref_px * (1 + direction * self._get(self.slip, coin) / 1e4)

    def cap_qty(self, coin: str, qty: float, px: float, equity: float) -> float:
        cap = min(self._get(self.max_lev, coin) * equity, self._get(self.max_pos, coin))
        if abs(qty) * px > cap:
            qty = np.sign(qty) * cap / px
        return qty

    def equity(self, marks: dict[str, float]) -> float:
        return self.cash + sum(p.qty * (marks[c] - p.entry_px) for c, p in self.positions.items())

    def qty(self, coin: str) -> float:
        p = self.positions.get(coin)
        return p.qty if p else 0.0

    # ---- trading
    def _pay_fee(self, pos: Position, notional: float) -> None:
        f = abs(notional) * self.fee
        self.cash -= f
        self.fees_paid += f
        pos.fees += f

    def trade_to(self, coin: str, target_qty: float, ref_px: float, ts, reason: str = "", equity: float | None = None, **meta) -> None:
        """Move the position in `coin` to `target_qty` at ref_px (+slippage, +fee)."""
        cur = self.qty(coin)
        if abs(target_qty - cur) < 1e-12:
            return
        if cur != 0 and (target_qty == 0 or np.sign(target_qty) != np.sign(cur)):
            self.close(coin, ref_px, ts, reason)
            cur = 0.0
            if target_qty == 0:
                return
        delta = target_qty - cur
        px = self.fill_price(coin, ref_px, int(np.sign(delta)))
        if cur == 0:
            eq = equity if equity is not None else self.cash
            pos = Position(coin, delta, px, ts, eq, meta=dict(meta))
            self.positions[coin] = pos
        else:
            pos = self.positions[coin]
            if np.sign(delta) == np.sign(cur):        # add: average in
                pos.entry_px = (pos.entry_px * cur + px * delta) / target_qty
            else:                                      # partial reduce: realize the reduced part
                pnl = -delta * (px - pos.entry_px)
                self.cash += pnl
                pos.realized += pnl
            pos.qty = target_qty
            pos.meta.update(meta)
        self._pay_fee(pos, delta * px)

    def close(self, coin: str, ref_px: float, ts, reason: str) -> None:
        pos = self.positions.pop(coin)
        px = self.fill_price(coin, ref_px, -int(np.sign(pos.qty)))
        pnl = pos.qty * (px - pos.entry_px)
        self.cash += pnl
        self._pay_fee(pos, pos.qty * px)
        gross = pnl + pos.realized
        self.trades.append(Trade(coin, "long" if pos.qty > 0 else "short", pos.entry_ts, ts, pos.entry_px, px,
                                 abs(pos.qty), gross, pos.fees, pos.funding, gross - pos.fees - pos.funding,
                                 pos.equity_at_entry, reason))

    def apply_funding(self, coin: str, rate: float, mark: float) -> None:
        """Hyperliquid: payment = position_size * oracle(≈mark) * hourly_rate; positive rate -> longs pay."""
        pos = self.positions.get(coin)
        if pos is None or not np.isfinite(rate):
            return
        pay = pos.qty * mark * rate
        self.cash -= pay
        self.funding_paid += pay
        pos.funding += pay

    def record(self, ts, marks: dict[str, float], worst: dict[str, float] | None = None) -> None:
        eq = self.equity(marks)
        if worst is None:
            wq = eq
        else:  # each position at its own adverse extreme within the bar (conservative)
            wq = self.cash + sum(p.qty * ((worst[c][0] if p.qty > 0 else worst[c][1]) - p.entry_px)
                                 for c, p in self.positions.items())
            wq = min(wq, eq)
        self.curve.append((ts, eq, wq, sum(abs(p.qty) * marks[c] for c, p in self.positions.items())))

    def results(self) -> dict:
        curve = pd.DataFrame(self.curve, columns=["ts", "equity", "equity_low", "gross_notional"]).set_index("ts")
        trades = pd.DataFrame([t.__dict__ for t in self.trades])
        return {"curve": curve, "trades": trades, "fees": self.fees_paid, "funding": self.funding_paid}


def funding_on_grid(funding: pd.DataFrame | None, index: pd.DatetimeIndex, freq: str) -> pd.DataFrame:
    """For bars labelled by open time t, the summed hourly funding rate paid at times in (t, t+freq].
    Applied at the bar close (before the next bar's open executes) on the position held during the bar."""
    if funding is None or funding.empty:
        return pd.DataFrame(index=index)
    s = funding.resample(freq, closed="right", label="right").sum(min_count=1)
    s.index = s.index - pd.Timedelta(freq)
    return s.reindex(index).fillna(0.0)
