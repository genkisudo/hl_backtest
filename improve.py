"""Run the pre-specified momentum improvement variants (config.yaml: momentum_variants) on IS and OOS.
OOS was already used once, so OOS numbers here are a second look, not a clean holdout."""
import pandas as pd

import load, report
from run import OUT, prop_block, run_strategy


def intraday_dd(curve: pd.DataFrame) -> tuple[float, int]:
    c = curve.copy()
    day = c.index.floor("D")
    start = c["equity"].shift(1).groupby(day).transform("first").fillna(c["equity"].iloc[0])  # equity at 00:00 UTC
    dd = (c["equity_low"] / start - 1).groupby(day).min()
    return dd.min(), int((dd <= -0.03).sum())


def main():
    b = load.bundle(); cfg = b["cfg"]
    names = list(cfg["momentum_variants"])
    rows = []
    for period, (s, e) in {"is": (cfg["is_start"], cfg["is_end"]), "oos": (cfg["oos_start"], cfg["oos_end"])}.items():
        for n in names:
            res = run_strategy(n, b, cfg, s, e)
            m = report.metrics(res)
            wd, n3 = intraday_dd(res["curve"])
            pr = {r["ruleset"]: r for r in prop_block(res, cfg, n)}
            row = {"period": period, "variant": n, "return": m["total_return"], "sharpe": m["sharpe"], "max_dd": m["max_dd"],
                   "worst_intraday_day": wd, "days_le_-3%": n3, "trades": m["trades"], "fees": m["fees"],
                   "avg_gross": res["curve"]["gross_notional"].mean() / cfg["starting_equity"]}
            for rs, r in pr.items():
                row[f"{rs}_first"] = r["first_challenge"]
                row[f"{rs}_mc_pass"] = r["mc_bootstrap_pass_prob"]
                row[f"{rs}_mc_breach"] = r["mc_bootstrap_breach_prob"]
            rows.append(row)
            print(period, n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k not in ("period", "variant")}, flush=True)
            res["curve"].to_parquet(OUT / period / f"{n}_curve.parquet")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "improve.csv", index=False)


if __name__ == "__main__":
    main()
