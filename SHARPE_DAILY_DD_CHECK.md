# Sharpe & daily drawdown — independent re-check

Recomputed directly from the saved equity curves (`output/{is,oos}/*_curve.parquet`) by `verify.py`,
which does **not** reuse `report.py`. Raw numbers: `output/verify.csv`.
IS = 2026-03-02 → 2026-08-31 (183 days), OOS = 2026-09-01 → 2026-12-05 (96 days). $100k start.

**Verdict:** the reported Sharpe, max drawdown and worst-day numbers match exactly. But the reported
"worst day" is close-to-close, which **understates** what Propr enforces. The intraday columns below are the
numbers to judge against the 3% (1-Step) / 5% (2-Step) daily-loss limits.

## Sharpe

| Strategy | IS reported | IS re-check (daily) | IS hourly | OOS reported | OOS re-check (daily) | OOS hourly | Ann. vol |
|---|---|---|---|---|---|---|---|
| Trend breakout | −2.01 | −2.01 | −1.84 | −2.29 | −2.29 | −1.82 | 3% |
| Momentum (1d) | 3.32 | 3.32 | 3.13 | 1.18 | 1.18 | 1.11 | 21–22% |
| Momentum (3d) | 3.61 | 3.61 | 3.54 | 1.94 | 1.94 | 1.97 | 22% |
| Mean reversion | −3.78 | −3.78 | −3.48 | −5.41 | −5.41 | −4.38 | 17–20% |
| Combined | 2.86 | 2.86 | 2.74 | 0.79 | 0.79 | 0.74 | 11–13% |

Comments:
- Daily Sharpe = mean/std of daily returns × √365 (crypto trades every day). The hourly-return Sharpe
  (× √8760) is a cross-check from a different sampling frequency. It agrees within ~0.2 everywhere, so the
  daily figure isn't an artefact of where the day boundary falls.
- **Statistical noise is large.** The standard error of a Sharpe estimate is ≈ √(365/days): about **±1.4 in-sample**
  and **±1.95 out-of-sample**. So momentum OOS (1.2–1.9) is not statistically distinguishable from zero.
  Trend and mean-reversion are reliably negative only because their losses are consistent.
- Dropping the single best day: momentum 1d goes OOS 1.18 → **0.74**, combined 0.79 → **0.31**.
  The OOS positive result leans heavily on one day.
- Trend's Sharpe is very negative but its volatility is tiny (3%/yr). It barely moves the account,
  so it can't reach a 10% target in any realistic time.

## Daily drawdown (Propr basis: equity vs 00:00 UTC day-start, incl. floating P&L)

"Worst intraday" uses each bar's worst mark-to-market equity, with every position at its own adverse extreme.
That is what Propr breaches on in real time.

| Strategy | Period | Worst day (close-to-close, reported) | **Worst intraday** | Date | Days ≤ −2% | Days ≤ −3% (1-Step breach) | Days ≤ −5% (2-Step breach) | 95th-pct day loss |
|---|---|---|---|---|---|---|---|---|
| Trend | IS | −0.52% | **−0.52%** | 05-11 | 0 | 0 | 0 | −0.30% |
| Trend | OOS | −0.53% | **−0.53%** | 10-13 | 0 | 0 | 0 | −0.29% |
| Momentum 1d | IS | −3.27% | **−5.08%** | 08-22 | 19 | 5 | 1 | −2.38% |
| Momentum 1d | OOS | −2.68% | **−3.89%** | 10-08 | 13 | 2 | 0 | −2.76% |
| Momentum 3d | IS | −3.29% | **−5.88%** | 08-22 | 12 | 4 | 1 | −2.14% |
| Momentum 3d | OOS | −2.21% | **−3.95%** | 10-08 | 12 | 1 | 0 | −2.63% |
| Mean reversion | IS | −4.92% | **−6.78%** | 08-07 | 15 | 5 | 1 | −2.33% |
| Mean reversion | OOS | −4.02% | **−4.02%** | 11-05 | 5 | 3 | 0 | −1.97% |
| Combined | IS | −1.88% | **−3.15%** | 08-22 | 4 | 1 | 0 | −1.32% |
| Combined | OOS | −1.55% | **−2.06%** | 10-08 | 1 | 0 | 0 | −1.45% |

Comments:
- **The close-to-close "worst day" in the main summary understates risk by 1–2.6 points** for momentum
  and mean reversion. Use the intraday column for prop decisions. (The prop simulation already did.)
- **Momentum vs 1-Step (3% daily):** 5 breach-level days in 183 IS days and 2 in 96 OOS days.
  That is roughly one every 1–1.5 months, and the 10% target takes ~1 month at best. This is why its 1-Step
  breach probability is 50–75%. Against 2-Step's 5% limit only 1 day in 9 months qualifies (2026-08-22 flash crash).
- **2026-08-22 05:00** is a real market-wide crash (SOL −13%, HYPE −11%, PUMP −21% wicks in one hour, on
  $200M+ hourly volume). It is the worst day for momentum and combined.
- **Combined** halves the momentum risk: only 1 IS day beyond −3% and none OOS. It is the only
  strategy whose daily-loss profile fits 1-Step. But its OOS Sharpe (0.79, 0.31 ex best day) is too low to
  reach +10% before the 6% static max-drawdown floor bites. Its OOS max DD was −8.9%.
- **Mean reversion's** typical day is mild, but its tail is bad (−6.8% intraday). The losses come from
  leverage-capped sizing hitting z = 4 stops.
- **Trend** never comes near any daily limit. Its problem is no edge, not risk.

## What this implies
1. Every number in the original report was correct. The only change is to read daily risk on the intraday basis.
2. None of the strategies has a Sharpe high enough, relative to its daily tail, for 1-Step.
   Momentum's edge is real-looking in-sample but statistically weak OOS.
3. If anything is pursued, it is momentum (3-day rebalance) on **2-Step** at reduced size, re-tested on
   more history. Scaling momentum to ~60% would put its worst intraday day near −3.5% (from −5.9%)
   while keeping most of the return. **This was not run.** It would need to be tested in-sample only,
   since the OOS period has been used.
