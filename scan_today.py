#!/usr/bin/env python3
"""
Daily Signal Scanner
====================
Runs the top validated indicator combinations from your latest backtest against
TODAY's market data and surfaces which S&P 500 stocks are firing BUY signals
right now — ranked by historical edge (Sharpe ratio + win rate).

This is the "research deliverable" side of the platform: backtests prove what
works historically, this script tells you what's setting up today.

Usage:
    # Standard scan: top 30 combos from latest backtest results
    python scan_today.py

    # Stricter: top 10 only, higher conviction
    python scan_today.py --top_n 10

    # Force a specific results file
    python scan_today.py --results_file results/sp500_top_signals_ranked_20250515-103000.csv

    # Lower the consensus threshold (default = 2 combos must agree)
    python scan_today.py --min_consensus 1
"""

import os
import ast
import glob
import time
import argparse
import pandas as pd
import numpy as np
from indicator_combinator import TechnicalIndicatorCombinator


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_latest_results(results_dir, pattern="sp500_top_signals_ranked_*.csv"):
    """Find the most recently modified ranked-results CSV."""
    files = glob.glob(os.path.join(results_dir, pattern))
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def parse_combo(combo_str):
    """Parse the 'combination' column back into a Python tuple."""
    if not isinstance(combo_str, str):
        return combo_str
    try:
        return ast.literal_eval(combo_str)
    except Exception:
        return None


def flatten_combo(combo):
    """Flatten nested tuples like (('A','B'),'C') → ['A','B','C']."""
    flat = []
    if combo is None:
        return flat
    for x in combo:
        if isinstance(x, tuple):
            flat.extend(x)
        else:
            flat.append(x)
    return flat


# ─────────────────────────────────────────────────────────────────────────────
# Core scanner
# ─────────────────────────────────────────────────────────────────────────────

def scan(top_n=30, results_file=None, min_consensus=2, results_dir=None, lookback_days=300):
    """
    Run today's signal scan.

    Args:
        top_n: Number of top validated combos to evaluate.
        results_file: Path to a specific ranked-results CSV. Falls back to latest.
        min_consensus: Minimum number of top combos that must agree on a ticker
                       for it to make the high-conviction list.
        results_dir: Output directory for today's scan reports.
        lookback_days: How many days of recent data to slice for signal evaluation.

    Returns:
        DataFrame of today's signals.
    """
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = results_dir or os.path.join(repo_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # ── 1. Load top combos from the latest backtest ──────────────────────────
    if results_file is None:
        results_file = find_latest_results(results_dir)
    if not results_file or not os.path.exists(results_file):
        print("ERROR: No backtest results found. Run run_backtest.py first.")
        print(f"Looked in: {results_dir}")
        return None

    print(f"Loading top combos from: {results_file}")
    ranked = pd.read_csv(results_file)
    if 'combination' not in ranked.columns:
        print("ERROR: Results file is missing 'combination' column.")
        return None

    # Prefer Sharpe ranking; fall back to existing avg_rank order
    if 'sharpe_ratio' in ranked.columns and ranked['sharpe_ratio'].notna().any():
        top = ranked.nlargest(top_n, 'sharpe_ratio').reset_index(drop=True)
    else:
        top = ranked.head(top_n).reset_index(drop=True)

    top['combo_parsed'] = top['combination'].apply(parse_combo)
    top = top[top['combo_parsed'].notna()].reset_index(drop=True)
    print(f"  Loaded {len(top)} top combinations.")

    # ── 2. Load market data + indicators from cache ──────────────────────────
    combinator = TechnicalIndicatorCombinator()
    print("\nLoading market data (from cache where possible)...")
    data = combinator.download_data(cache_days_threshold=2, verbose=False)
    if data is None or data.empty:
        print("ERROR: Could not load market data.")
        return None

    print("Loading indicators (from cache where possible)...")
    data_with_indicators = combinator.calculate_indicators(
        data, use_cache=True, verbose=False
    )
    if data_with_indicators is None or data_with_indicators.empty:
        print("ERROR: No indicator data available.")
        return None

    # Slice to recent window — keeps per-stock signal generation fast
    latest_date = data_with_indicators.index.get_level_values('date').max()
    cutoff = latest_date - pd.Timedelta(days=lookback_days)
    recent = data_with_indicators[data_with_indicators.index.get_level_values('date') > cutoff]

    tickers = recent.index.get_level_values('ticker').unique()
    print(f"  Scanning {len(tickers)} stocks as of {pd.Timestamp(latest_date).date()}.")

    # Build per-ticker frames once
    ticker_groups = {}
    for t in tickers:
        try:
            td = recent.xs(t, level='ticker').sort_index()
            if len(td) >= 50:
                ticker_groups[t] = td
        except KeyError:
            continue

    # ── 3. Run each top combo against every stock; record TODAY's signal ─────
    print(f"\nEvaluating {len(top)} combos × {len(ticker_groups)} stocks...")
    rows = []
    for _, row in top.iterrows():
        combo = row['combo_parsed']
        flat = flatten_combo(combo)
        if not flat:
            continue

        win_rate = float(row.get('win_probability', np.nan))
        sharpe = float(row.get('sharpe_ratio', np.nan))
        sortino = float(row.get('sortino_ratio', np.nan))
        max_dd = float(row.get('max_drawdown', np.nan))

        for ticker, td in ticker_groups.items():
            needed = ['close'] + [c for c in flat if c in td.columns]
            if len(needed) < 2:
                continue
            try:
                signals = combinator._generate_signals_vectorized_weighted(
                    td[needed], tuple(flat), weights=None, params=None
                )
                if len(signals) == 0:
                    continue
                last_sig = int(signals.iloc[-1])
                if last_sig != 1:
                    continue  # only surface buys
                rows.append({
                    'ticker': ticker,
                    'combo': str(combo),
                    'signal': 'BUY',
                    'win_rate': win_rate,
                    'sharpe_ratio': sharpe,
                    'sortino_ratio': sortino,
                    'max_drawdown': max_dd,
                    'price': float(td['close'].iloc[-1]),
                    'as_of': pd.Timestamp(td.index[-1]).date(),
                })
            except Exception:
                continue

    if not rows:
        print("\nNo buy signals fired today across the top combos. Stay patient.")
        return pd.DataFrame()

    signals_df = pd.DataFrame(rows)

    # ── 4. Aggregate per ticker — conviction = combos in agreement ───────────
    per_ticker = (
        signals_df.groupby('ticker')
        .agg(
            n_combos_firing=('combo', 'count'),
            avg_win_rate=('win_rate', 'mean'),
            avg_sharpe=('sharpe_ratio', 'mean'),
            avg_sortino=('sortino_ratio', 'mean'),
            worst_drawdown=('max_drawdown', 'min'),
            price=('price', 'first'),
            as_of=('as_of', 'first'),
            example_combo=('combo', 'first'),
        )
        .reset_index()
    )

    # Conviction score: count × avg_sharpe (rewards consensus + historical edge)
    per_ticker['conviction_score'] = (
        per_ticker['n_combos_firing'] * per_ticker['avg_sharpe'].fillna(0)
    )
    per_ticker = per_ticker.sort_values('conviction_score', ascending=False).reset_index(drop=True)

    # ── 5. Save outputs ──────────────────────────────────────────────────────
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    raw_csv = os.path.join(results_dir, f"signals_today_raw_{timestamp}.csv")
    agg_csv = os.path.join(results_dir, f"signals_today_aggregated_{timestamp}.csv")
    md_path = os.path.join(results_dir, f"signals_today_{timestamp}.md")

    signals_df.to_csv(raw_csv, index=False)
    per_ticker.to_csv(agg_csv, index=False)

    # ── 6. Markdown report (the LinkedIn-ready / Substack-ready output) ──────
    high_conv = per_ticker[per_ticker['n_combos_firing'] >= min_consensus]
    today_str = pd.Timestamp.today().strftime('%B %d, %Y')

    with open(md_path, 'w') as f:
        f.write(f"# Daily Signal Report — {today_str}\n\n")
        f.write(f"_Generated from top {len(top)} walk-forward validated indicator combinations._\n\n")
        f.write(f"**Total signals fired:** {len(signals_df)} across {len(per_ticker)} stocks.\n")
        f.write(f"**High-conviction setups** (≥{min_consensus} combos agreeing): **{len(high_conv)}**\n\n")

        if len(high_conv):
            f.write("## High-Conviction Setups\n\n")
            f.write("| Rank | Ticker | Combos Firing | Avg Win Rate | Avg Sharpe | Worst DD | Conviction | Price |\n")
            f.write("|------|--------|---------------|--------------|------------|----------|------------|-------|\n")
            for i, r in high_conv.head(20).iterrows():
                f.write(
                    f"| {i+1} | **{r['ticker']}** | {int(r['n_combos_firing'])} | "
                    f"{r['avg_win_rate']*100:.1f}% | {r['avg_sharpe']:.2f} | "
                    f"{r['worst_drawdown']*100:.1f}% | {r['conviction_score']:.1f} | "
                    f"${r['price']:.2f} |\n"
                )
            f.write("\n")
        else:
            f.write(f"## No high-conviction setups today (≥{min_consensus} combos agreeing)\n\n")

        f.write("## All Tickers with Active Signals\n\n")
        f.write("| Ticker | Combos | Avg Sharpe | Conviction | Price |\n")
        f.write("|--------|--------|------------|------------|-------|\n")
        for _, r in per_ticker.head(50).iterrows():
            f.write(
                f"| {r['ticker']} | {int(r['n_combos_firing'])} | "
                f"{r['avg_sharpe']:.2f} | {r['conviction_score']:.1f} | "
                f"${r['price']:.2f} |\n"
            )

        f.write("\n---\n\n")
        f.write("_Risk disclaimer: signals reflect historical performance only. ")
        f.write("Not investment advice. Past performance ≠ future returns._\n")

    # ── 7. Console summary ───────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"SCAN COMPLETE — {pd.Timestamp.today().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*80}")
    print(f"  {len(signals_df)} total signals fired across {len(per_ticker)} stocks")
    print(f"  {len(high_conv)} high-conviction setups (≥{min_consensus} combos agreeing)\n")

    if len(high_conv):
        print("TOP 10 HIGH-CONVICTION SETUPS:\n")
        cols = ['ticker', 'n_combos_firing', 'avg_win_rate', 'avg_sharpe', 'conviction_score', 'price']
        display = high_conv.head(10)[cols].copy()
        display['avg_win_rate'] = (display['avg_win_rate'] * 100).round(1).astype(str) + '%'
        display['avg_sharpe'] = display['avg_sharpe'].round(2)
        display['conviction_score'] = display['conviction_score'].round(1)
        display['price'] = '$' + display['price'].round(2).astype(str)
        print(display.to_string(index=False))

    print(f"\nFiles saved:")
    print(f"  {md_path}")
    print(f"  {raw_csv}")
    print(f"  {agg_csv}")
    return per_ticker


def main():
    parser = argparse.ArgumentParser(
        description="Run today's S&P 500 signal scan using top validated combos."
    )
    parser.add_argument('--top_n', type=int, default=30,
                        help='Number of top combinations to evaluate (default: 30).')
    parser.add_argument('--results_file', type=str, default=None,
                        help='Path to a specific ranked-results CSV. Defaults to latest in ./results/.')
    parser.add_argument('--min_consensus', type=int, default=2,
                        help='Min combos that must agree for high-conviction list (default: 2).')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory for today\'s scan reports.')
    parser.add_argument('--lookback_days', type=int, default=300,
                        help='Days of recent data sliced for signal evaluation (default: 300).')

    args = parser.parse_args()
    scan(
        top_n=args.top_n,
        results_file=args.results_file,
        min_consensus=args.min_consensus,
        results_dir=args.output_dir,
        lookback_days=args.lookback_days,
    )


if __name__ == "__main__":
    main()
