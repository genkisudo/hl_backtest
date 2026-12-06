"""Usage:
    python run.py            # in-sample: backtests, prop sim, Monte Carlo, parameter-stability heatmaps
    python run.py --oos      # out-of-sample, ONCE, with the frozen config (refuses to re-run without --force)
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

import load
import montecarlo
import prop_rules
import report
from strategies import mean_reversion, momentum, trend

OUT = Path(__file__).resolve().parent / "output"


def run_strategy(name: str, b: dict, cfg: dict, start: str, end: str, equity: float | None = None) -> dict:
    if name == "trend":
        return trend.run(b["bars"]["4h"], b["funding"], cfg["trend"], cfg, start, end, equity)
    if name == "mean_reversion":
        return mean_reversion.run(b["bars"]["15min"], b["funding"], cfg["mean_reversion"], cfg, start, end, equity)
    if name.startswith("momentum") or name in cfg.get("momentum_variants", {}):
        p = dict(cfg["momentum"])
        if name == "momentum_reb3":
            p["rebalance_days"] = 3
        elif name in cfg.get("momentum_variants", {}):
            p.update(cfg["momentum_variants"][name])
        return momentum.run(b["h1"], b["daily_close"], b["daily_notional"], b["funding"], p, cfg, start, end, equity)
    if name == "combined":
        eq0 = cfg["starting_equity"]
        parts = [run_strategy(n, b, cfg, start, end, eq0 * w) for n, w in zip(cfg["combined"]["components"], cfg["combined"]["weights"])]
        idx = parts[1]["curve"].index.union(parts[0]["curve"].index)
        curves = []
        for pr in parts:
            c = pr["curve"].reindex(idx)
            c["equity"] = c["equity"].ffill()
            c["gross_notional"] = c["gross_notional"].ffill()
            # a 4h bar's worst point is applied to every hour in it (conservative)
            c["equity_low"] = c["equity_low"].ffill()
            curves.append(c.bfill())
        curve = sum(curves)
        trades = pd.concat([p["trades"].assign(sleeve=n) for p, n in zip(parts, cfg["combined"]["components"])], ignore_index=True)
        return {"curve": curve, "trades": trades, "fees": sum(p["fees"] for p in parts), "funding": sum(p["funding"] for p in parts)}
    raise ValueError(name)


def prop_block(res: dict, cfg: dict, tag: str) -> list[dict]:
    rows = []
    eq0 = cfg["starting_equity"]
    for rs_name, rules in cfg["prop"]["rulesets"].items():
        one = prop_rules.first_breach(res["curve"], rules, eq0)
        roll = prop_rules.rolling_challenges(res["curve"], rules, eq0, cfg["prop"]["funded_days"])
        row = {"run": tag, "ruleset": rs_name,
               "first_challenge": "PASS" if one["passed"] else ("BREACH" if one["breached"] else "open"),
               "first_days_to_pass": one["days_to_pass"],
               "first_breach_rule": one["rule"], "first_breach_bar": str(one["breach_ts"]) if one["breach_ts"] is not None else None,
               "hist_starts": len(roll), "hist_pass_rate": roll.passed.mean(), "hist_breach_rate": roll.breached.mean(),
               "hist_median_days_to_pass": roll.days_to_pass.median()}
        for mode in ("shuffle", "bootstrap"):
            mc = montecarlo.simulate(res["curve"], rules, eq0, cfg["montecarlo"], cfg["prop"]["funded_days"], mode)
            for k in ("pass_prob", "breach_prob", "median_days_to_pass", "exp_payout_if_pass", "ev"):
                row[f"mc_{mode}_{k}"] = mc[k]
        rows.append(row)
    return rows


STRATS = ["trend", "momentum", "momentum_reb3", "mean_reversion", "combined"]


def evaluate(period: str, b: dict, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    start, end = (cfg["is_start"], cfg["is_end"]) if period == "is" else (cfg["oos_start"], cfg["oos_end"])
    d = OUT / period
    d.mkdir(parents=True, exist_ok=True)
    mrows, prow = [], []
    for s in STRATS:
        res = run_strategy(s, b, cfg, start, end)
        tag = f"{s}|{period}"
        m = report.metrics(res); m["run"] = tag
        mrows.append(m)
        prow += prop_block(res, cfg, tag)
        report.plot_equity(res, f"{s} — {period.upper()} {start} → {end}", d / f"{s}_equity.png")
        res["trades"].to_csv(d / f"{s}_trades.csv", index=False)
        res["curve"].to_parquet(d / f"{s}_curve.parquet")
        print(f"  {tag}: return {m['total_return']:.1%}, sharpe {m['sharpe']:.2f}, maxDD {m['max_dd']:.1%}, trades {m['trades']}", flush=True)
    return pd.DataFrame(mrows).set_index("run"), pd.DataFrame(prow).set_index(["run", "ruleset"])


GRIDS = {
    "trend": ("entry_channel", [10, 15, 20, 30, 40, 55], "exit_channel", [5, 10, 15, 20]),
    "mean_reversion": ("z_entry", [2.0, 2.25, 2.5, 2.75, 3.0], "lookback", [30, 40, 50, 75, 100]),
    "momentum": ("lookback_days", [7, 10, 14, 21, 30], "n_long", [2, 3, 4, 5]),
}


def stability(b: dict, cfg: dict) -> pd.DataFrame:
    d = OUT / "is"
    rows = []
    for s, (pr, rv, pc, cv) in GRIDS.items():
        grid = pd.DataFrame(index=rv, columns=cv, dtype=float)
        for a in rv:
            for c in cv:
                cc = copy.deepcopy(cfg)
                cc[s][pr] = a; cc[s][pc] = c
                if pc == "n_long":
                    cc[s]["n_short"] = c
                if s == "trend" and c >= a:
                    continue
                res = run_strategy(s, b, cc, cfg["is_start"], cfg["is_end"])
                grid.loc[a, c] = report.metrics(res)["sharpe"]
        chosen = (cfg[s][pr], cfg[s][pc])
        report.plot_heatmap(grid, s, pc, pr, chosen, d / f"{s}_stability.png")
        grid.to_csv(d / f"{s}_stability.csv")
        f = report.stability_flags(grid, chosen); f["strategy"] = s
        rows.append(f)
        print(f"  stability {s}: {f}", flush=True)
    return pd.DataFrame(rows).set_index("strategy")


def summary_table(m: pd.DataFrame, p: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    act = cfg["prop"]["active"]
    pp = p.xs(act, level="ruleset")
    cols = ["total_return", "CAGR", "sharpe", "max_dd", "worst_day", "trades", "win_rate", "profit_factor", "fees", "funding_paid"]
    s = m[cols].join(pp[["first_challenge", "hist_pass_rate", "mc_bootstrap_pass_prob", "mc_bootstrap_breach_prob",
                         "mc_bootstrap_median_days_to_pass", "mc_bootstrap_ev"]])
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oos", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    b = load.bundle()
    cfg = b["cfg"]
    OUT.mkdir(exist_ok=True)
    if not args.oos:
        print("IN-SAMPLE", cfg["is_start"], "->", cfg["is_end"])
        m, p = evaluate("is", b, cfg)
        st = stability(b, cfg)
        (OUT / "is" / "metrics.csv").write_text(m.to_csv()); (OUT / "is" / "prop.csv").write_text(p.to_csv())
        st.to_csv(OUT / "is" / "stability_flags.csv")
        (OUT / "is" / "summary.md").write_text(report.fmt_table(summary_table(m, p, cfg)))
        print(report.fmt_table(summary_table(m, p, cfg)))
        return
    lock = OUT / "oos.lock"
    if lock.exists() and not args.force:
        raise SystemExit(f"OOS already run ({lock.read_text().strip()}). Re-running invites tuning on OOS; use --force only if code (not params) changed.")
    print("OUT-OF-SAMPLE", cfg["oos_start"], "->", cfg["oos_end"])
    m, p = evaluate("oos", b, cfg)
    (OUT / "oos" / "metrics.csv").write_text(m.to_csv()); (OUT / "oos" / "prop.csv").write_text(p.to_csv())
    (OUT / "oos" / "summary.md").write_text(report.fmt_table(summary_table(m, p, cfg)))
    lock.write_text(json.dumps({k: cfg[k] for k in ("trend", "mean_reversion", "momentum")}, default=str))
    print(report.fmt_table(summary_table(m, p, cfg)))


if __name__ == "__main__":
    main()
