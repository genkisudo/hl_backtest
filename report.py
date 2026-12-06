"""Metrics, charts, heatmaps, summary tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def metrics(res: dict) -> dict:
    c = res["curve"]
    eq = c["equity"]
    d = eq.resample("1D").last()
    d0 = pd.concat([pd.Series([eq.iloc[0]], index=[d.index[0] - pd.Timedelta(days=1)]), d])
    r = d0.pct_change().dropna()
    days = max((c.index[-1] - c.index[0]).total_seconds() / 86400, 1)
    tot = eq.iloc[-1] / eq.iloc[0] - 1
    dd = eq / eq.cummax() - 1
    ddl = c["equity_low"] / eq.cummax() - 1
    t = res["trades"]
    n = len(t)
    wins, losses = (t[t.net_pnl > 0], t[t.net_pnl <= 0]) if n else (t, t)
    hold = ((t.exit_ts - t.entry_ts).dt.total_seconds() / 3600).mean() if n else np.nan
    dn = r[r < 0]
    return {
        "total_return": tot,
        "CAGR": (1 + tot) ** (365 / days) - 1,
        "sharpe": r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else np.nan,
        "sortino": r.mean() / np.sqrt((dn ** 2).mean()) * np.sqrt(365) if len(dn) else np.nan,
        "max_dd": dd.min(),
        "max_dd_intrabar": ddl.min(),
        "worst_day": r.min(),
        "trades": n,
        "win_rate": len(wins) / n if n else np.nan,
        "avg_win": wins.net_pnl.mean() if len(wins) else np.nan,
        "avg_loss": losses.net_pnl.mean() if len(losses) else np.nan,
        "profit_factor": wins.net_pnl.sum() / -losses.net_pnl.sum() if len(losses) and losses.net_pnl.sum() < 0 else np.nan,
        "avg_hold_h": hold,
        "exposure": (c["gross_notional"] > 0).mean(),
        "avg_gross_lev": (c["gross_notional"] / eq).mean(),
        "fees": res["fees"],
        "funding_paid": res["funding"],
    }


def plot_equity(res: dict, title: str, path: Path) -> None:
    c = res["curve"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    a.plot(c.index, c["equity"], color="#1f5fa8", lw=1.2)
    a.axhline(c["equity"].iloc[0], color="#999", lw=0.8, ls="--")
    a.set_title(title, loc="left", fontsize=11)
    a.set_ylabel("equity ($)")
    a.grid(alpha=.25)
    dd = c["equity"] / c["equity"].cummax() - 1
    b.fill_between(c.index, dd * 100, 0, color="#c0392b", alpha=.5, lw=0)
    b.set_ylabel("drawdown %")
    b.grid(alpha=.25)
    for s in (a, b):
        s.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def stability_flags(grid: pd.DataFrame, chosen: tuple) -> dict:
    """grid: rows/cols = parameter values, values = Sharpe. Looks at the 8 neighbours of the chosen cell."""
    ri, ci = list(grid.index).index(chosen[0]), list(grid.columns).index(chosen[1])
    v = grid.iloc[ri, ci]
    nb = [grid.iloc[i, j] for i in range(ri - 1, ri + 2) for j in range(ci - 1, ci + 2)
          if (i, j) != (ri, ci) and 0 <= i < grid.shape[0] and 0 <= j < grid.shape[1] and np.isfinite(grid.iloc[i, j])]
    nb = np.array(nb)
    pos = (nb > 0).mean() if len(nb) else np.nan
    med = np.median(nb) if len(nb) else np.nan
    fragile = bool(v > 0 and (pos < 0.5 or med < 0.5 * v))
    return {"chosen_sharpe": v, "neighbour_median_sharpe": med, "neighbours_positive": pos,
            "grid_positive": float((grid.to_numpy()[np.isfinite(grid.to_numpy())] > 0).mean()),
            "is_best_cell": bool(np.nanmax(grid.to_numpy()) == v), "fragile": fragile}


def plot_heatmap(grid: pd.DataFrame, title: str, xl: str, yl: str, chosen: tuple, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(1.1 * grid.shape[1] + 2.5, 0.6 * grid.shape[0] + 1.8))
    m = np.nanmax(np.abs(grid.to_numpy()))
    im = ax.imshow(grid.to_numpy(), cmap="RdBu", vmin=-m, vmax=m, aspect="auto")
    ax.set_xticks(range(grid.shape[1]), grid.columns)
    ax.set_yticks(range(grid.shape[0]), grid.index)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.iloc[i, j]
            if np.isfinite(v):
                bold = (grid.index[i], grid.columns[j]) == chosen
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        fontweight="bold" if bold else "normal", color="black")
    ri, ci = list(grid.index).index(chosen[0]), list(grid.columns).index(chosen[1])
    ax.add_patch(plt.Rectangle((ci - .5, ri - .5), 1, 1, fill=False, ec="black", lw=2))
    ax.set_title(title + " (in-sample Sharpe; box = chosen)", fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fmt_table(df: pd.DataFrame) -> str:
    pct = {"total_return", "CAGR", "max_dd", "max_dd_intrabar", "worst_day", "win_rate", "exposure",
           "pass_prob", "breach_prob", "unresolved_prob", "hist_pass_rate", "hist_breach_rate"}
    out = df.copy().astype(object)
    for c in df.columns:
        for i in df.index:
            v = df.loc[i, c]
            if isinstance(v, (float, np.floating)):
                out.loc[i, c] = "n/a" if not np.isfinite(v) else (f"{v*100:.1f}%" if (c in pct or c.endswith(("_prob", "_rate"))) else f"{v:,.2f}" if abs(v) < 100 else f"{v:,.0f}")
    return out.to_markdown()
