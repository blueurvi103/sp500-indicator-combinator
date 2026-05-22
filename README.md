# S&P 500 Technical Indicator Combination Backtester

A systematic, data-driven research platform for identifying which combinations of technical indicators produce the best risk-adjusted trading signals across the entire S&P 500 universe — and surfacing which stocks are firing those signals today.

Rather than manually testing indicator combinations one at a time, this project exhaustively backtests every valid combination of 1–4 indicators across all 503 S&P 500 constituents over 10 years of data — then ranks each strategy by Sharpe ratio, win rate, drawdown, profit factor, and more.

---

## What it does

### 1. Research engine (`run_backtest.py`)
- **Downloads** 10 years of daily OHLCV data for all ~503 S&P 500 stocks via `yfinance`
- **Calculates** 100+ technical indicators per stock:
  - Trend: SMA/EMA (5–200), MACD, ADX ± DI
  - Momentum: RSI, Stochastic, Williams %R, CCI
  - Volatility: Bollinger Bands, ATR
  - Volume: OBV, CMF
- **Generates** every valid combination of 1–3 indicators (~30,000+ combinations)
- **Backtests** each combination using a fully vectorised weighted-voting signal engine
  - Transaction costs modeled (10 bps round-trip default, configurable)
  - Risk-adjusted metrics: Sharpe, Sortino, Calmar, max drawdown, profit factor
  - Compounded return ("what would $1 become") alongside aggregate metrics
- **Walk-forward validates** top combinations on out-of-sample data to detect overfitting
- **Compares against SPY benchmark** to measure true alpha vs passive investing
- **Ranks** by a quality-weighted composite score (Sharpe and Sortino get 2× weight)

### 2. Live scanner (`scan_today.py`)
- Loads top validated combinations from your latest backtest
- Runs them against **today's** market data
- Surfaces every S&P 500 stock firing a buy signal right now
- Ranks by **conviction score** = `(combos in agreement) × (avg Sharpe)`
- Outputs a markdown report ready for publication / personal use

---

## Methodology

### Signal generation — weighted voting

Each indicator independently votes buy (+1) or sell (−1) based on standard rules:

| Indicator | Buy | Sell |
|-----------|-----|------|
| RSI | < 30 (oversold) | > 70 (overbought) |
| SMA / EMA | Price crosses above | Price crosses below |
| MACD | MACD crosses above signal line | MACD crosses below signal line |
| Bollinger Bands | Price touches lower band | Price touches upper band |
| Stochastic | K crosses above D in oversold zone | K crosses below D in overbought zone |
| ADX + DI | ADX > 25 and +DI > −DI | ADX > 25 and +DI < −DI |
| Williams %R | < −80 | > −20 |
| CCI | > 100 | < −100 |
| CMF | > 0 | < 0 |

The side with the most weighted votes wins. Ties → hold.

### Backtest rules

- **Entry**: first bar with a net buy signal while flat
- **Exit**: first bar with a net sell signal, or after `max_holding_period` bars (default: 10)
- Aggregated across every trade on every stock in the universe

### Performance metrics

| Metric | Description |
|--------|-------------|
| `win_probability` | % of trades that were profitable |
| `compounded_return` | Realistic portfolio return — `prod(1 + r) − 1` if you reinvested every trade |
| `overall_return` | Aggregate statistical sum of all trade returns (across all stocks) |
| `average_profit` / `average_loss` | Mean per-winning / per-losing trade |
| `sharpe_ratio` | Risk-adjusted return, annualized using avg holding period |
| `sortino_ratio` | Like Sharpe but only penalizes downside deviation |
| `max_drawdown` | Worst peak-to-trough % decline in the compounded equity curve |
| `calmar_ratio` | Annualized return / abs(max drawdown) — return per unit of pain |
| `profit_factor` | Gross profit / gross loss (> 1.5 is the tradeable bar) |
| `alpha_vs_benchmark` | `compounded_return` − SPY buy-and-hold over same period |

### Walk-forward validation — the credibility test

With 30,000 combinations, ~1,500 will look great purely by chance (5% false-positive rate). Walk-forward separates real edges from statistical noise:

1. **Train**: full backtest on the first 70% of the date range (in-sample)
2. **Rank**: top N combos by Sharpe ratio
3. **Test**: re-run those N combos on the remaining 30% (out-of-sample)
4. **Flag**: a combo is "robust" only if out-of-sample Sharpe stays above 50% of in-sample Sharpe

In practice, **60–80% of "winning" combos fail this test**. The ones that survive are real.

### Transaction costs

Default 10 basis points round-trip models realistic retail commission (~$0 with modern brokers) plus slippage (~5–10 bps). Many "winning" combos that look great gross become unprofitable net of costs — that's the point.

```bash
python run_backtest.py --transaction_cost_bps 20    # higher friction
python run_backtest.py --transaction_cost_bps 0     # gross returns only
```

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Quick smoke test on 5 stocks (~2 min)
python run_backtest.py --test_mode

# 3. Full S&P 500 backtest (data + indicators cached after first run)
python run_backtest.py

# 4. Full backtest with walk-forward validation (recommended)
python run_backtest.py --walk_forward --top_n 20

# 5. Scan today's market for stocks firing top-combo buy signals
python scan_today.py --top_n 30 --min_consensus 2
```

> **First-run note:** The first full execution downloads ~10 years of data for 503 stocks and calculates all indicators (~10–15 min). Every subsequent run loads from cache and goes straight to backtesting.

---

## CLI options

### `run_backtest.py`

| Flag | Default | Description |
|------|---------|-------------|
| `--start_date` | 10 years ago | Backtest start (YYYY-MM-DD) |
| `--end_date` | Today | Backtest end (YYYY-MM-DD) |
| `--min_indicators` | 1 | Minimum indicators per combination |
| `--max_indicators` | 3 | Maximum indicators per combination (hard cap: 4) |
| `--no_parallel` | Off | Disable multithreading (debugging only) |
| `--max_workers` | auto | Thread pool size |
| `--test_mode` | Off | Run on 5 stocks: AAPL MSFT GOOGL AMZN META |
| `--output_dir` | `./results/` | Where to save result CSVs |
| `--force_recalculate` | Off | Ignore indicator cache |
| `--cache_days` | 7 | Max age of cached market data in days |
| `--transaction_cost_bps` | 10 | Round-trip cost in basis points (10 = 0.1%) |
| `--benchmark` | SPY | Ticker for alpha comparison (empty to skip) |
| `--walk_forward` | Off | Run train/test validation after main backtest |
| `--train_ratio` | 0.7 | Walk-forward in-sample fraction |
| `--top_n` | 20 | Top combos validated out-of-sample |
| `--rank_metric` | sharpe_ratio | Metric for selecting top combos to validate |

### `scan_today.py`

| Flag | Default | Description |
|------|---------|-------------|
| `--top_n` | 30 | Number of top validated combos to evaluate |
| `--results_file` | latest | Path to a specific ranked-results CSV |
| `--min_consensus` | 2 | Min combos that must agree for high-conviction list |
| `--lookback_days` | 300 | Days of recent data sliced for signal evaluation |
| `--output_dir` | `./results/` | Directory for today's scan reports |

---

## Outputs

All files saved to `./results/` with a timestamp.

### From `run_backtest.py`

| File | Contents |
|------|----------|
| `sp500_top_signals_ranked_<ts>.csv` | Top 200 unique combinations, quality-weighted composite rank |
| `sp500_full_results_<ts>.csv` | Every combination tested (full dataset) |
| `sp500_sector_performance_<ts>.csv` | Performance aggregated by GICS sector |
| `sp500_walk_forward_<ts>.csv` | In-sample vs out-of-sample comparison (when `--walk_forward`) |

### From `scan_today.py`

| File | Contents |
|------|----------|
| `signals_today_<ts>.md` | Markdown report with high-conviction setups + all signals |
| `signals_today_aggregated_<ts>.csv` | One row per ticker: combos firing, avg Sharpe, conviction |
| `signals_today_raw_<ts>.csv` | One row per ticker × combo (for deep analysis) |

---

## Project structure

```
├── indicator_combinator.py   # Core engine: download → indicators → backtest → rank
├── run_backtest.py           # Research CLI — discover what works historically
├── scan_today.py             # Live scanner — surface today's buy signals
├── requirements.txt
├── .gitignore
├── README.md
├── cache/                    # Auto-created, gitignored (raw + indicator data)
└── results/                  # Auto-created, gitignored (CSVs + scan reports)
```

---

## Performance

Backtesting is fully vectorised with NumPy `searchsorted` for trade extraction — runs ~50–200× faster than naive bar-by-bar loops.

| Mode | Combinations | Typical runtime |
|------|-------------|-----------------|
| Test (5 stocks, 1–2 indicators) | ~200 | 1–2 min |
| 1 indicator (503 stocks) | ~80 | 5–10 min |
| 1–2 indicators (503 stocks) | ~3,000 | 15–25 min |
| 1–3 indicators (503 stocks) | ~30,000 | 30–60 min |
| Walk-forward overlay | +20 combos × 2 windows | +10–20 min |

Data and indicators are cached — subsequent runs skip straight to backtesting.

---

## Roadmap

- [x] Transaction cost modelling (slippage + commission)
- [x] Walk-forward validation (in-sample / out-of-sample split)
- [x] Sharpe, Sortino, Calmar, profit factor, max drawdown
- [x] Benchmark comparison (alpha vs SPY)
- [x] Compounded return (real portfolio return)
- [x] Live scanner with conviction scoring
- [x] Quality-weighted composite ranking
- [ ] Regime filter (only trade when SPY > 200-day MA)
- [ ] Equity curve visualisation (Plotly)
- [ ] Multi-asset support (ETFs, sectors, commodities, crypto)
- [ ] Auto-weight indicators by information ratio
- [ ] Weekly research-note PDF generator

---

## Disclaimer

This project is for **educational and research purposes only**. Past signal performance does not guarantee future results. This is not financial advice. Always do your own due diligence before risking capital.

---

## Author

Built by Avi as part of quantitative financial research.
Feedback and contributions welcome — open an issue or pull request.
