# How the backtest works, and the recommended strategy (2026-12-06)

## Checks
- The volatility scaling uses only days that have already closed, up to the day before each rebalance, so it doesn't see the future.
- The baseline reproduces the earlier results exactly (out-of-sample (OOS) +11.2%, Sharpe 1.94).
- The 12 existing unit tests pass. They cover the original engine and the prop rules, not the new options.

## How the backtest works
1. **Data:** every Hyperliquid perp trade comes from ClickHouse (`raw_node_fills_by_block`). Each trade appears twice there, once per side, so duplicates are removed before building 15m, 1h and daily price bars. Funding rates come from Hyperliquid's public API, because ClickHouse has none for this period.
2. **No look-ahead:** signals use only bars that have already closed, and orders fill at the next bar's open. Fees (0.045%) and slippage (2–5 bps) are charged on every trade, and funding is charged hourly on open positions.
3. **Stops:** stop-losses are checked within each bar using its high and low. Equity is also tracked at its worst point within each hour.
4. **Prop rules:** the equity curve goes through Propr's rules. Daily loss is measured intraday against equity at 00:00 UTC, and the static or trailing drawdown is checked too. This is done once from the start, from every possible start day, and in 5,000 Monte Carlo resamples of daily returns.
5. **Periods:** parameters were set using in-sample data (Mar–Aug 2026). Out-of-sample data (Sep–Dec 2026) was held out and tested once. The improvement test (`IMPROVED_STRATEGIES.md`) ran on it a second time, so it is no longer a clean holdout.

## Recommended strategy: market-neutral momentum with volatility targeting
Every 3 days, the strategy goes long the 3 strongest and short the 3 weakest of the 15 most-traded Hyperliquid perps, ranked by 14-day risk-adjusted return. It works because crypto winners and losers tend to keep moving for a while. Being long and short at the same time cancels most of the overall market move, so profit comes from the gap between strong and weak coins. Volatility targeting scales the whole book down when recent volatility runs above 1% a day. That cut the worst day from −5.9% to −4.3% in-sample and −2.7% out-of-sample, inside the 2-Step challenge's 5% daily limit.

| Period | Return | Sharpe | Worst intraday day | 2-Step pass (Monte Carlo) |
|---|---|---|---|---|
| In-sample | +38.0% | 3.76 | −4.3% | 85% |
| Out-of-sample (second look) | +5.9% | 1.37 | −2.7% | 36% |

## Caveats
- **Thin evidence:** the result rests on only 9 months of data, and each Sharpe is uncertain by about ±1.4–2.
- **Fragile tuning:** the 14-day lookback was the best setting in the parameter grid, and nearby settings did much worse.
- **Weak out-of-sample pass rate:** only 36% of Monte Carlo runs passed 2-Step out-of-sample, against 85% in-sample.
- **Next step:** paper-trade it for 1–2 months before paying for a challenge.

Config: `momentum_variants.mom3_voltarget` in `config.yaml`. To reproduce, run `../.venv/bin/python improve.py`.
