# Momentum improvements: test results (run 2026-12-06)

Reproduce with `../.venv/bin/python improve.py`. Raw numbers are in `output/improve.csv`, and each variant's equity curve is in `output/{is,oos}/<variant>_curve.parquet`.

## What was tested

Trend and mean reversion were dropped because both lost money in-sample and out-of-sample. Every variant below is the cross-sectional momentum strategy. Each one adds a single change on top of the 3-day-rebalance baseline. The settings were written into `config.yaml` (`momentum_variants`) **before** any of them was run, and none of them was tuned.

| Variant | Change |
|---|---|
| `mom3_baseline` | 3-day rebalance (same as the earlier `momentum_reb3`) |
| `mom3_voltarget` | Scales the whole book so its trailing 20-day volatility is about **1%/day**. Positions are never scaled up. |
| `mom3_daystop` | Closes everything when intraday equity falls **−2%** below 00:00 UTC equity, then re-enters the next day |
| `mom3_diversify` | **5 longs + 5 shorts**, max weight **6%**, per-position stop **−8%** (checked hourly) |
| `mom3_lookbacks` | Signal is the average score over **7, 14 and 21-day** lookbacks |
| `mom1_band` | Daily rebalance, but skips any trade that changes a weight by less than **3%** |
| `mom3_all` | All of the above together |
| `mom3_volt_div` | Volatility targeting + diversification. ⚠️ **Chosen after seeing the results** (post-hoc). |

**Caveat on the out-of-sample (OOS) numbers.** The OOS period (2026-09-01 → 12-05) had already been used once. These OOS figures are a second look and no longer a clean holdout. Any variant chosen because of them needs a forward test, such as paper trading from 2026-12-06.

`Worst day` = worst intraday equity relative to 00:00 UTC equity, the same basis Propr uses. `MC pass` = pass probability from the Monte Carlo bootstrap simulation.

## In-sample (2026-03-02 → 08-31)

| Variant | Return | Sharpe | Max DD | Worst day | Days ≤−3% | Avg gross | Fees | 1-Step MC pass / breach | 2-Step MC pass / breach |
|---|---|---|---|---|---|---|---|---|---|
| baseline | +46.9% | 3.61 | −7.0% | −5.9% | 4 | 0.71× | $1,744 | 54% / 46% | 54% / 46% |
| **voltarget** | +38.0% | **3.76** | **−6.0%** | **−4.3%** | 2 | 0.57× | $1,450 | 60% / 40% | **85% / 15%** |
| daystop | +12.8% | 1.10 | −17.0% | −5.9% | 1 | 0.63× | $2,336 | 52% / 48% | 32% / 68% |
| diversify | +14.1% | 1.60 | −8.0% | −4.9% | 3 | 0.57× | $1,438 | 35% / 65% | 44% / 53% |
| lookbacks | +15.1% | 1.37 | −11.4% | −5.4% | 3 | 0.62× | $1,584 | 40% / 60% | 32% / 68% |
| band (1d) | +42.0% | 3.20 | −9.5% | −5.3% | 5 | 0.72× | $2,929 | 52% / 48% | 52% / 48% |
| all | +6.2% | 0.81 | −9.3% | **−3.0%** | **0** | 0.51× | $1,394 | 53% / 39% | 26% / 69% |
| volt_div ⚠️ | +15.7% | 1.90 | −6.0% | −4.7% | 2 | 0.54× | $1,376 | 37% / 62% | 53% / 39% |

## Out-of-sample (2026-09-01 → 12-05), second look

| Variant | Return | Sharpe | Max DD | Worst day | Days ≤−3% | Avg gross | Fees | 1-Step MC pass / breach | 2-Step MC pass / breach |
|---|---|---|---|---|---|---|---|---|---|
| baseline | +11.2% | 1.94 | −13.1% | −4.0% | 1 | 0.63× | $816 | 38% / 62% | 38% / 62% |
| voltarget | +5.9% | 1.37 | −11.7% | −2.7% | 0 | 0.48× | $673 | 56% / 42% | 36% / 63% |
| daystop | −7.2% | −0.98 | −20.8% | −3.0% | 0 | 0.55× | $1,325 | 24% / 76% | 8% / 92% |
| **diversify** | +9.9% | **2.29** | **−8.5%** | **−2.6%** | **0** | 0.56× | $858 | **72% / 26%** | 52% / 47% |
| lookbacks | +12.0% | 2.01 | −13.4% | −3.5% | 2 | 0.65× | $817 | 32% / 68% | 41% / 59% |
| band (1d) | +4.8% | 0.94 | −15.4% | −3.8% | 3 | 0.64× | $1,457 | 20% / 80% | 24% / 76% |
| all | −2.5% | −0.48 | −11.7% | −2.4% | 0 | 0.47× | $931 | 20% / 75% | 6% / 92% |
| volt_div ⚠️ | +8.7% | 2.12 | −8.5% | −2.6% | 0 | 0.52× | $813 | 69% / 27% | 49% / 48% |

Sanity check: the baseline matches the earlier `momentum_reb3` run exactly (IS Sharpe 3.61, OOS +11.2% / 1.94), so the new options don't change default behaviour. All 12 unit tests still pass.

## Comments

1. **Volatility targeting is the only change that helped in both periods.** It lowered the worst day in both periods (−5.9% → −4.3% IS, −4.0% → −2.7% OOS) and kept IS Sharpe level (3.61 → 3.76). In-sample, the 2-Step pass rate rose from 54% to 85%. Returns fall roughly in proportion to the lower average exposure. It is the change with the strongest case for adoption.
2. **Diversifying gave the best OOS result but a much weaker IS one** (Sharpe 1.60 vs 3.61). Spreading across 10 names dilutes the edge, which sits in the top and bottom 3. In return it cut daily tail risk: 0 days at −3% or worse OOS, and a 72% 1-Step pass rate. The two periods disagree, so treat this as a risk-versus-return tradeoff, not a free improvement.
3. **The −2% daily stop made things worse** (OOS −7.2%, IS max drawdown −17%). It sold near intraday lows and bought back the next day, so it locked in losses and missed the rebounds. Its fills are conservative: each coin closes at its worst price in the bar, which overstates the damage a little but doesn't change the conclusion. It also didn't remove the bad days, because a single hourly bar can gap through the −2% level. **Don't use it.**
4. **Averaging lookbacks** barely changed OOS and hurt IS. **The no-trade band on daily rebalancing** was worse than simply rebalancing every 3 days. Neither is worth keeping.
5. **Stacking everything (`mom3_all`) killed the edge.** It met the drawdown goal (worst day −3.0% IS, −2.4% OOS, no −3% days) but returned only +6% IS and −2.5% OOS. Too many overlays removed the profit along with the risk.
6. **`volt_div` (post-hoc) roughly matches diversify alone.** It looks fine OOS, but it was chosen after seeing these results, so its OOS numbers are optimistic.
7. **Noise.** With 6 months IS and 3 months OOS, each Sharpe has an error of about ±1.4–2. The differences in comments 1–2 are suggestive, not proven.

## Recommendation

- **Candidate to trade:** `mom3_voltarget` (3-day rebalance, 1% daily volatility target) on the **2-Step** challenge. It is the only variant that improved in both periods, and on 2-Step its worst days (−4.3% IS, −2.7% OOS) stay inside the 5% daily limit.
- **More conservative alternative:** `mom3_diversify`, if the 1-Step 3% daily limit matters more than return.
- **Before paying a challenge fee:** paper-trade the chosen variant for 1–2 months from 2026-12-06. That forward period is the only clean test left.
