"""Independent re-check of Sharpe and daily drawdown from saved equity curves (does not use report.py)."""
import numpy as np, pandas as pd
S = ["trend", "momentum", "momentum_reb3", "mean_reversion", "combined"]
rows = []
for per in ("is", "oos"):
    rep = pd.read_csv(f"output/{per}/metrics.csv", index_col=0)
    for s in S:
        c = pd.read_parquet(f"output/{per}/{s}_curve.parquet")
        eq, lo = c["equity"], c["equity_low"]
        day = eq.index.normalize()
        close = eq.groupby(day).last()
        ds = close.shift(1); ds.iloc[0] = eq.iloc[0]          # equity at 00:00 UTC
        r = close / ds - 1                                     # daily close-to-close
        intr = lo.groupby(day).min() / ds - 1                  # worst intraday vs day start (Propr daily-loss basis)
        hr = eq.resample("1h").last().ffill().pct_change().dropna()
        rows.append({
            "period": per, "strategy": s, "days": len(r),
            "sharpe_reported": rep.loc[f"{s}|{per}", "sharpe"],
            "sharpe_daily": r.mean() / r.std() * np.sqrt(365),
            "sharpe_hourly": hr.mean() / hr.std() * np.sqrt(365 * 24),
            "sharpe_daily_ex_best_day": r.drop(r.idxmax()).mean() / r.drop(r.idxmax()).std() * np.sqrt(365),
            "ann_vol": r.std() * np.sqrt(365),
            "worst_day_reported": rep.loc[f"{s}|{per}", "worst_day"],
            "worst_day_close": r.min(), "worst_day_close_date": r.idxmin().date(),
            "worst_intraday": intr.min(), "worst_intraday_date": intr.idxmin().date(),
            "days_intraday_le_-2%": int((intr <= -0.02).sum()),
            "days_intraday_le_-3%": int((intr <= -0.03).sum()),
            "days_intraday_le_-5%": int((intr <= -0.05).sum()),
            "p95_intraday_loss": intr.quantile(0.05),
            "max_dd_close": (eq / eq.cummax() - 1).min(),
            "max_dd_reported": rep.loc[f"{s}|{per}", "max_dd"],
        })
df = pd.DataFrame(rows)
pd.set_option("display.width", 300)
print(df.round(4).to_string())
df.to_csv("output/verify.csv", index=False)
