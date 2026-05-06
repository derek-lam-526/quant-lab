# Trading Report Metrics Guide

Use the trading report as a strategy investigation tool, not a generic portfolio tear sheet. Read the metrics in groups rather than one by one.

## Return And Drawdown

| # | Metric | What it diagnoses |
|---:|---|---|
| 1 | Total Return | Overall strategy result. |
| 2 | CAGR | Annualized return. |
| 3 | Benchmark Return | Whether the strategy beats passive benchmark exposure. |
| 4 | Excess Return | Strategy return minus benchmark return. |
| 9 | Calmar Ratio | Return relative to max drawdown. |
| 10 | Max Drawdown | Worst peak-to-trough loss. |
| 11 | Average Drawdown | Typical underwater depth. |
| 12 | Max Drawdown Duration | Longest recovery pain. |
| 13 | Current Drawdown | Current underwater state. |
| 20 | Ulcer Index | Combined depth and persistence of drawdowns. |

## Return Quality And Tail Risk

| # | Metric | What it diagnoses |
|---:|---|---|
| 5 | Annualized Volatility | Return instability. |
| 6 | Downside Volatility | Bad volatility only. |
| 7 | Sharpe Ratio | Return per unit total risk. |
| 8 | Sortino Ratio | Return per unit downside risk. |
| 14 | Worst Day | Single-day tail loss. |
| 15 | Worst Month | Monthly tail loss. |
| 16 | Skewness | Whether returns are crash-prone or lottery-like. |
| 17 | Kurtosis | Fat-tail behaviour. |
| 18 | VaR | Estimated loss threshold. |
| 19 | CVaR / Expected Shortfall | Average loss in the tail. |

## Benchmark Relationship

| # | Metric | What it diagnoses |
|---:|---|---|
| 21 | Alpha | Return unexplained by benchmark exposure. |
| 22 | Beta | Market sensitivity. |
| 23 | Correlation to Benchmark | Similarity to benchmark. |
| 24 | Tracking Error | Active-return volatility. |
| 25 | Information Ratio | Excess return per unit active risk. |
| 26 | Up-Capture Ratio | Participation in rising benchmark periods. |
| 27 | Down-Capture Ratio | Participation in falling benchmark periods. |

## Trade Behaviour

| # | Metric | What it diagnoses |
|---:|---|---|
| 28 | Number of Trades | Strategy activity. |
| 29 | Number of Fills | Execution activity. |
| 30 | Fills per Trade | Partial-fill or execution complexity. |
| 31 | Win Rate | Percentage of profitable trades. |
| 32 | Average Winner | Typical winning trade size. |
| 33 | Average Loser | Typical losing trade size. |
| 34 | Payoff Ratio | Average winner divided by average loser. |
| 35 | Profit Factor | Gross profit divided by gross loss. |
| 36 | Expectancy per Trade | Average expected P&L per trade. |
| 37 | Median Trade Return | Typical trade outcome. |
| 38 | Largest Winner | Best trade. |
| 39 | Largest Loser | Worst trade. |
| 40 | Consecutive Losses | Losing-streak risk. |
| 41 | Average Holding Period | Whether strategy is short, medium, or long term. |
| 42 | Trade Return Std Dev | Dispersion of trade outcomes. |

## Costs, Exposure, And Signal Quality

| # | Metric | What it diagnoses |
|---:|---|---|
| 43 | Gross Return before Costs | Raw signal performance. |
| 44 | Net Return after Costs | Realistic strategy performance. |
| 45 | Total Cost Drag | How much return costs remove. |
| 46 | Cost per Trade | Execution friction per trade. |
| 47 | Turnover | How aggressively the strategy reallocates. |
| 48 | Exposure % | Percentage of time capital is invested. |
| 49 | Signal Hit Rate | Whether entries predict correct next-bar direction. |
| 50 | Whipsaw Count | How often the signal flips unprofitably. |

## First Metrics To Check

Start with Sharpe, Sortino, Calmar, max drawdown duration, alpha, beta, information ratio, up/down capture, profit factor, expectancy, payoff ratio, holding period, turnover, gross-versus-net return, cost drag, signal hit rate, and whipsaw count.

If strategy results look good but these diagnostics are weak, treat the backtest as fragile until the trade log and signal charts explain why.
