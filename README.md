# Hyperliquid perp strategies vs Propr prop-firm rules

## Run
```bash
cd backtest
../.venv/bin/python fetch.py          # pull + cache 15m candles from ClickHouse (~4 min, once)
../.venv/bin/python -m pytest -q tests
../.venv/bin/python run.py            # in-sample: backtests, prop sim, Monte Carlo, stability heatmaps
../.venv/bin/python run.py --oos      # out-of-sample, ONCE (writes output/oos.lock; refuses to rerun)
```
Outputs: `output/{is,oos}/` → `summary.md`, `metrics.csv`, `prop.csv`, `*_equity.png`, `*_trades.csv`,
`*_curve.parquet`; stability heatmaps `output/is/*_stability.png` + `stability_flags.csv`.

## Layout
`data.py` SQL + parquet cache + funding API · `load.py` builds bar sets · `features.py` indicators ·
`strategies/{trend,mean_reversion,momentum}.py` event loops · `engine.py` fills/fees/funding/equity ·
`prop_rules.py` challenge simulation · `montecarlo.py` · `report.py` · `run.py` · `config.yaml`.

## Periods
Data in ClickHouse starts 2025-07-27. Backtest window requested: 2026-03-02 → 2026-12-05.
In-sample 2026-03-02 → 2026-08-31 (6 months), out-of-sample 2026-09-01 → 2026-12-05 (~3 months).
Indicator warm-up uses data from 2026-01-01 (no trading before the window start).

## Assumptions
- **Prices**: candles built in SQL from perp fills (`raw_node_fills_by_block`), one row per `fill_id`
  (collapses the buyer/seller pair and unmerged ReplacingMergeTree duplicates). Core perps only: spot,
  outcome markets and HIP-3 builder-dex markets are excluded. Bars with no trades are flat at the last close.
- **Execution**: signals on closed bars, fills at the next bar's open. Stops are intrabar; a gap through
  the stop fills at the open. Slippage 2 bps BTC/ETH, 5 bps others, always adverse. Taker fee 0.045%/side.
- **Funding**: ClickHouse has no funding history for this period, so hourly rates come from Hyperliquid's
  public `fundingHistory` API (cached). Paid on the position held through each hour, at that bar's close
  price (≈ oracle). Positive rate → longs pay.
- **Prop rules (Propr, read 2026-12-06 from propr.xyz/faq/rules)**: 1-Step $100k: 10% target, 3% daily loss
  vs 00:00 UTC equity incl. floating P&L, 6% static DD, $999 fee. 2-Step: 5% then 10% targets, 5% daily,
  8% trailing DD (floor = peak − 8% of initial, never above initial), $749. No min days, no time limit,
  80% split. Leverage caps BTC/ETH 5×, other crypto 2×; position caps $1M BTC/ETH, $100k others.
  Breaches are checked on each bar's **worst** equity (each position at its own adverse extreme in the bar —
  conservative); targets on bar close. Breach is checked before the target in the same bar.
- **Sizing**: all sizing is % of equity, so an equity curve is rescaled to start any challenge at $100k.
- **Payout** (for EV): after passing, the same strategy runs 30 days on the funded account; payout =
  80% × profit at day 30, or 0 if breached. EV = pass rate × E[payout | pass] − fee. A single payout only.
- **Monte Carlo**: unit = one UTC day of strategy P&L (day return + worst intraday equity). "shuffle"
  permutes historical days; "bootstrap" is a stationary block bootstrap (mean block 5 days) starting at a
  random date. 5,000 paths, 180-day cap (anything unresolved is reported as neither pass nor breach).
  Day-level units, not raw trade P&Ls, because momentum/combined hold many overlapping positions and the
  daily-loss rule needs the intraday path. "Historical starts" = a fresh challenge at every 00:00 in the period.
- **Momentum**: universe = top 15 core perps by trailing 30-day notional, point in time, ≥30 days of history,
  traded that day. Score = 14d return / (14d daily-return std × √14). Inverse-vol weights, ±50% gross per side.
  **The 10%-per-coin cap binds**: 3 longs + 3 shorts at ≤10% each ⇒ gross ≈ 0.6×, not 1×. Excess is not
  redistributed. Coins with no trades for 24h are exited at the last price (causal delisting rule).
- **Combined**: trend and momentum each run on $50k; equity summed on an hourly grid.

## Known limitations
- Short history: 6 months IS / 3 months OOS. Heatmaps and Monte Carlo are noisy; OOS MC resamples only ~95 days.
- Prop-firm fills may differ from Hyperliquid trade prints (B-book replication, latency, partial fills).
  Opens are the first trade of the bar, not a quote; no order-book depth model beyond fixed slippage bps.
- Funding uses the bar close as the mark for every payment in the bar (4h bars: up to 4 payments).
- Combined curve: inside a 4h trend bar, the hourly grid shows that bar's close/worst equity, so breach
  timing can be off by up to 3 hours.
- Trailing-DD peak uses bar-close equity (Propr may use a tick-level high-water mark → slightly stricter).
- One OOS run was made (`output/oos.lock`). Do not tune on it.
