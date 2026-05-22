#!/usr/bin/env python3
"""
SP500 Technical Indicator Backtest Runner
==========================================
Downloads S&P 500 data, calculates technical indicators, generates every
combination of 1–N indicators, and backtests each combination to find the
signals with the best historical performance.

Includes risk-adjusted metrics (Sharpe, Sortino, Calmar, max drawdown),
transaction cost modeling, benchmark comparison vs SPY, and walk-forward
validation to detect overfitting.

Usage examples:
    # Quick test on 5 stocks
    python run_backtest.py --test_mode

    # Full S&P 500 run with default 10 bps transaction cost
    python run_backtest.py

    # Walk-forward validation: split 70/30 train/test, validate top 20 combos
    python run_backtest.py --walk_forward --top_n 20

    # Custom transaction costs and date range
    python run_backtest.py --transaction_cost_bps 20 --start_date 2020-01-01
"""

import pandas as pd
import numpy as np
import argparse
import os
import time
from indicator_combinator import TechnicalIndicatorCombinator


def main():
    parser = argparse.ArgumentParser(
        description="Backtest technical indicator combinations across S&P 500 stocks."
    )
    parser.add_argument('--start_date', type=str, default=None,
                        help='Start date (YYYY-MM-DD). Defaults to 10 years ago.')
    parser.add_argument('--end_date', type=str, default=None,
                        help='End date (YYYY-MM-DD). Defaults to today.')
    parser.add_argument('--min_indicators', type=int, default=1,
                        help='Minimum indicators per combination (default: 1).')
    parser.add_argument('--max_indicators', type=int, default=3,
                        help='Maximum indicators per combination (default: 3, hard cap: 4).')
    parser.add_argument('--no_parallel', action='store_true',
                        help='Disable parallel processing (default: parallel is ON).')
    parser.add_argument('--max_workers', type=int, default=None,
                        help='Thread pool size for parallel mode.')
    parser.add_argument('--test_mode', action='store_true',
                        help='Run on 5 stocks only (AAPL, MSFT, GOOGL, AMZN, META).')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory to save CSV results.')
    parser.add_argument('--progress_interval', type=int, default=100,
                        help='Print progress every N combinations.')
    parser.add_argument('--force_recalculate', action='store_true',
                        help='Ignore indicator cache and recalculate from scratch.')
    parser.add_argument('--cache_days', type=int, default=7,
                        help='Accept cached data this many days old (default: 7).')

    # ── New: transaction costs + benchmark + walk-forward ────────────────────
    parser.add_argument('--transaction_cost_bps', type=float, default=10.0,
                        help='Round-trip transaction cost in basis points (default: 10 bps = 0.1%). '
                             'Models commission + slippage. Set to 0 for gross returns.')
    parser.add_argument('--benchmark', type=str, default='SPY',
                        help='Benchmark ticker for alpha comparison (default: SPY). '
                             'Set to empty string to skip.')
    parser.add_argument('--walk_forward', action='store_true',
                        help='Run train/test walk-forward validation after main backtest. '
                             'Detects overfit combinations.')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help='Walk-forward train/test split ratio (default: 0.7 = 70%% train).')
    parser.add_argument('--top_n', type=int, default=20,
                        help='Number of top combinations to validate out-of-sample (default: 20).')
    parser.add_argument('--rank_metric', type=str, default='sharpe_ratio',
                        help='Metric to rank in-sample combinations by (default: sharpe_ratio). '
                             'Options: sharpe_ratio, sortino_ratio, overall_return, win_probability')

    args = parser.parse_args()

    combinator = TechnicalIndicatorCombinator(
        start_date=args.start_date,
        end_date=args.end_date,
        data_dir=args.output_dir,
    )

    # ── Data download ─────────────────────────────────────────────────────────
    if args.test_mode:
        print("Test mode — using 5 stocks: AAPL, MSFT, GOOGL, AMZN, META")
        symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
        data = combinator.download_data(symbols=symbols, cache_days_threshold=args.cache_days)
        if data is None or data.empty:
            print("ERROR: Could not download test data. Check internet connection.")
            return
        data_with_indicators = combinator.calculate_indicators(
            data,
            use_cache=True,
            force_recalculate=args.force_recalculate,
            verbose=True,
        )
    else:
        print("Downloading data for all S&P 500 stocks (cached after first run)...")
        data = combinator.download_data(cache_days_threshold=args.cache_days)
        if data is None or data.empty:
            print("ERROR: No data downloaded. Check internet connection.")
            return

        print("Calculating technical indicators (cached after first run)...")
        data_with_indicators = combinator.calculate_indicators(
            data,
            use_cache=True,
            force_recalculate=args.force_recalculate,
            verbose=True,
        )

    if data_with_indicators is None or data_with_indicators.empty:
        print("ERROR: Indicator calculation produced no data. Exiting.")
        return

    # ── Combinations ──────────────────────────────────────────────────────────
    effective_max = min(args.max_indicators, 4)
    print(f"\nGenerating indicator combinations ({args.min_indicators}–{effective_max} indicators)...")
    combinator.generate_combinations(max_indicators=effective_max, min_indicators=args.min_indicators)

    # ── Benchmark (compute up front so we have it for context) ────────────────
    benchmark = None
    if args.benchmark and not args.test_mode:
        print(f"\nFetching benchmark: {args.benchmark}...")
        benchmark = combinator.get_benchmark_return(symbol=args.benchmark)
        if benchmark:
            print(f"  {args.benchmark} total return:      {benchmark['total_return']*100:>7.2f}%")
            print(f"  {args.benchmark} annualized return: {benchmark['annualized_return']*100:>7.2f}%")
            print(f"  {args.benchmark} Sharpe ratio:      {benchmark['sharpe_ratio']:>7.3f}")
            print(f"  {args.benchmark} max drawdown:      {benchmark['max_drawdown']*100:>7.2f}%")

    # ── Main backtest ─────────────────────────────────────────────────────────
    print(f"\nRunning backtests with {args.transaction_cost_bps} bps round-trip transaction cost...")
    t0 = time.time()
    use_parallel = not args.no_parallel
    combinator.run_backtest(
        data_with_indicators,
        max_indicators=effective_max,
        min_indicators=args.min_indicators,
        parallel=use_parallel,
        max_workers=args.max_workers,
        progress_interval=args.progress_interval,
        transaction_cost_bps=args.transaction_cost_bps,
    )
    print(f"Backtesting completed in {time.time() - t0:.1f}s")

    # ── Output dir + timestamp ────────────────────────────────────────────────
    results_dir = args.output_dir if args.output_dir else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'results'
    )
    os.makedirs(results_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")

    # Compute alpha vs benchmark — uses compounded_return (real portfolio return)
    # not overall_return (which is a noisy SUM across all trades).
    if benchmark and 'compounded_return' in combinator.results.columns:
        combinator.results['alpha_vs_benchmark'] = (
            combinator.results['compounded_return'] - benchmark['total_return']
        )

    # Top 200 combinations ranked across all metrics
    ranked = combinator.rank_signals_all_metrics(top_n=200)
    top_path = os.path.join(results_dir, f"sp500_top_signals_ranked_{timestamp}.csv")
    ranked.to_csv(top_path)
    print(f"\nTop 200 combinations saved to {top_path}")
    print("\nTop 10 combinations (by quality-weighted composite rank):")
    display_cols = [c for c in ['combination', 'compounded_return', 'win_probability',
                                 'sharpe_ratio', 'sortino_ratio', 'max_drawdown',
                                 'profit_factor', 'total_trades']
                    if c in ranked.columns]
    print(ranked.head(10)[display_cols].to_string())

    # Full results
    full_path = combinator.save_results(filename=f"sp500_full_results_{timestamp}.csv")
    print(f"\nFull results saved to {full_path}")

    # Sector breakdown
    try:
        sector_df = combinator.analyze_sector_performance()
        sector_path = os.path.join(results_dir, f"sp500_sector_performance_{timestamp}.csv")
        sector_df.to_csv(sector_path, index=False)
        print(f"\nSector performance saved to {sector_path}")
        print("\nTop 3 sectors by average return:")
        print(sector_df.head(3).to_string(index=False))
    except Exception as e:
        print(f"\nSector analysis skipped: {e}")

    # ── Walk-forward validation (the credibility test) ────────────────────────
    if args.walk_forward and not args.test_mode:
        print(f"\n{'='*80}")
        print(f"WALK-FORWARD VALIDATION (this is where overfit combos die)")
        print(f"{'='*80}")
        try:
            wf_results = combinator.run_walk_forward_validation(
                data_with_indicators,
                train_ratio=args.train_ratio,
                top_n=args.top_n,
                rank_metric=args.rank_metric,
                parallel=use_parallel,
                max_workers=args.max_workers,
                transaction_cost_bps=args.transaction_cost_bps,
                min_indicators=args.min_indicators,
                max_indicators=effective_max,
            )
            wf_path = os.path.join(results_dir, f"sp500_walk_forward_{timestamp}.csv")
            wf_results.to_csv(wf_path, index=False)
            print(f"\nWalk-forward results saved to {wf_path}")
            print("\nTop 10 ROBUST combinations (in-sample vs out-of-sample):")
            if 'is_robust' in wf_results.columns:
                robust = wf_results[wf_results['is_robust']].sort_values('oos_sharpe_ratio', ascending=False)
                print(robust.head(10).to_string(index=False))
        except Exception as e:
            print(f"Walk-forward validation failed: {e}")

    # ── HEADLINE FINDINGS (LinkedIn-screenshot-ready) ─────────────────────────
    print(f"\n{'='*80}")
    print(f"HEADLINE FINDINGS — S&P 500 INDICATOR COMBINATION STUDY")
    print(f"{'='*80}")

    df = combinator.results
    n_combos = len(df)

    if 'compounded_return' in df.columns and 'sharpe_ratio' in df.columns:
        median_cr = df['compounded_return'].median()
        median_sharpe = df['sharpe_ratio'].median()
        n_profitable = (df['compounded_return'] > 0).sum()
        n_beat_spy = (df['compounded_return'] > (benchmark['total_return'] if benchmark else 0)).sum()
        n_sharpe_above_1 = (df['sharpe_ratio'] > 1.0).sum()

        print(f"  Total combinations tested:           {n_combos:>8,}")
        print(f"  Profitable (after {args.transaction_cost_bps:.0f} bps costs):       {n_profitable:>8,} ({n_profitable/max(n_combos,1)*100:.1f}%)")
        if benchmark:
            print(f"  Beat SPY buy-and-hold:               {n_beat_spy:>8,} ({n_beat_spy/max(n_combos,1)*100:.1f}%)")
        print(f"  With Sharpe > 1.0 (tradeable bar):    {n_sharpe_above_1:>8,} ({n_sharpe_above_1/max(n_combos,1)*100:.1f}%)")
        print(f"  Median compounded return:            {median_cr*100:>7.2f}%")
        print(f"  Median Sharpe ratio:                 {median_sharpe:>7.2f}")

    if benchmark:
        print(f"\n  Benchmark: {args.benchmark} returned {benchmark['total_return']*100:.2f}% "
              f"(Sharpe {benchmark['sharpe_ratio']:.2f}, max DD {benchmark['max_drawdown']*100:.2f}%) "
              f"over the same period.")

    # Best by Sharpe
    if 'sharpe_ratio' in df.columns and len(df):
        best = df.nlargest(1, 'sharpe_ratio').iloc[0]
        print(f"\n  ★ Best combo by Sharpe: {best.get('combination', 'N/A')}")
        print(f"      Sharpe: {best.get('sharpe_ratio', 0):.2f}  |  "
              f"Win rate: {best.get('win_probability', 0)*100:.1f}%  |  "
              f"Compounded: {best.get('compounded_return', 0)*100:.2f}%  |  "
              f"Max DD: {best.get('max_drawdown', 0)*100:.2f}%")

    print(f"\n{'='*80}\n")
    print("Average statistics across all combinations:")
    combinator.print_average_statistics()
    print("\nDone.")


if __name__ == "__main__":
    main()
