"""
SP500 Technical Indicator Combinator
=====================================
Backtests every combination of technical indicators across S&P 500 stocks to
identify which indicator combinations produce the best trading signals.

Usage (standalone):
    python run_backtest.py

Or import the class directly:
    from indicator_combinator import TechnicalIndicatorCombinator
"""

import os
import ssl
import pandas as pd
import numpy as np
import datetime
import time
import yfinance as yf
from tqdm import tqdm
import pickle
import itertools
import ta
import warnings
import requests
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings('ignore')

# Fix SSL certificate verification on macOS (Python 3.9 doesn't use system certs by default)
try:
    import certifi
    _SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL_CONTEXT = ssl.create_default_context()
    _SSL_CONTEXT.check_hostname = False
    _SSL_CONTEXT.verify_mode = ssl.CERT_NONE

# Columns that are raw price/volume data or metadata — never used as trading indicators
_NON_INDICATOR_COLS = frozenset({
    'open', 'high', 'low', 'close', 'volume', 'adj close',
    'daily_return', 'weekly_return', 'monthly_return', 'sector',
})


class TechnicalIndicatorCombinator:
    
    def __init__(self, start_date=None, end_date=None, data_dir=None):
        """Initialize the Technical Indicator Combinator."""
        import datetime
        self.end_date = end_date if end_date else datetime.datetime.now().strftime('%Y-%m-%d')
        self.start_date = start_date if start_date else (datetime.datetime.now() - datetime.timedelta(days=365*10)).strftime('%Y-%m-%d')
        self.data_dir = data_dir if data_dir else os.path.dirname(os.path.abspath(__file__))

        # Create cache directory if it doesn't exist
        self.cache_dir = os.path.join(self.data_dir, 'cache')
        os.makedirs(self.cache_dir, exist_ok=True)

        # Now get SP500 symbols after cache_dir is defined
        self.sp500_symbols = self._get_sp500_symbols()
        self.indicators = {}
        self.indicator_combinations = []
        self.results = pd.DataFrame()  # Always a DataFrame

        # Define performance metrics to track
        self.metrics = [
            'daily_return', 'weekly_return', 'monthly_return', 'overall_return',
            'sector_performance', 'largest_winning_trade', 'average_profit',
            'largest_return', 'win_probability', 'avg_signal_duration'
        ]

    def _get_sp500_symbols(self, use_cache=True):
        """Get the list of S&P 500 symbols.
        
        Args:
            use_cache (bool, optional): Whether to use cached symbols if available. Defaults to True.
            
        Returns:
            pd.DataFrame: DataFrame with S&P 500 symbols and metadata.
        """
        cache_path = os.path.join(self.cache_dir, "sp500_symbols.pkl")
        
        # Check if cached data exists
        if use_cache and os.path.exists(cache_path):
            try:
                sp500 = pd.read_pickle(cache_path)
                print(f"Loaded {len(sp500)} S&P 500 symbols from cache.")
                return sp500
            except Exception as e:
                print(f"Error loading cached S&P 500 symbols: {e}. Fetching fresh data...")
        
        url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
        headers = {
            'User-Agent': (
                'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/124.0.0.0 Safari/537.36'
            )
        }
        try:
            # Use requests so we control SSL and headers — avoids macOS Python cert
            # issues and Wikipedia 403s from missing User-Agent.
            try:
                import certifi
                resp = requests.get(url, headers=headers, timeout=15, verify=certifi.where())
            except ImportError:
                resp = requests.get(url, headers=headers, timeout=15, verify=False)
            resp.raise_for_status()
            sp500 = pd.read_html(StringIO(resp.text))[0]
            sp500['Symbol'] = sp500['Symbol'].str.replace('.', '-', regex=False)

            # Save to cache
            if use_cache:
                try:
                    os.makedirs(self.cache_dir, exist_ok=True)
                    sp500.to_pickle(cache_path)
                    print(f"Saved S&P 500 symbols to cache.")
                except Exception as e:
                    print(f"Error saving S&P 500 symbols to cache: {e}")

            return sp500
        except Exception as e:
            print(f"Error fetching S&P 500 symbols: {e}")
            return pd.DataFrame(columns=['Symbol', 'Security', 'GICS Sector', 'GICS Sub-Industry'])
    
    def download_data(self, symbols=None, verbose=True, use_cache=True, cache_days_threshold=1):
        """Download historical data for the specified symbols.
        
        Args:
            symbols (list, optional): List of symbols to download. Defaults to S&P 500 symbols.
            verbose (bool, optional): Whether to show progress. Defaults to True.
            use_cache (bool, optional): Whether to use cached data if available. Defaults to True.
            cache_days_threshold (int, optional): Number of days after which to refresh cache. Defaults to 1.
        
        Returns:
            pd.DataFrame: DataFrame with historical data.
        """
        if symbols is None:
            symbols = self.sp500_symbols['Symbol'].tolist()
        
        # Create a cache filename based on symbols and date range
        symbols_str = '_'.join(sorted(symbols)) if len(symbols) <= 5 else f"{len(symbols)}_stocks"
        cache_filename = f"stock_data_{symbols_str}_{self.start_date}.csv"
        cache_path = os.path.join(self.cache_dir, cache_filename)
        
        # Check if cached data exists and is recent enough
        need_fresh_data = True
        if use_cache and os.path.exists(cache_path):
            try:
                # Check when the file was last modified
                file_mod_time = datetime.datetime.fromtimestamp(os.path.getmtime(cache_path))
                current_time = datetime.datetime.now()
                days_since_update = (current_time - file_mod_time).days
                
                # Check the last date in the data
                cached_data = pd.read_csv(cache_path)
                if 'date' in cached_data.columns:
                    cached_data['date'] = pd.to_datetime(cached_data['date'])
                    last_date = cached_data['date'].max()
                    current_date = datetime.datetime.now().date()
                    days_since_last_data = (current_date - last_date.date()).days
                    
                    if verbose:
                        print(f"Cache is {days_since_update} days old. Last data point is from {last_date.date()}, {days_since_last_data} days ago.")
                    
                    # If cache is recent enough and has recent data, use it
                    if days_since_last_data <= cache_days_threshold:
                        if verbose:
                            print(f"Using cached data from {cache_path}")
                        need_fresh_data = False
                        
                        # Set the index properly for the cached data
                        cached_data = cached_data.set_index(['date', 'ticker'])
                        return cached_data
                    else:
                        if verbose:
                            print(f"Cached data is {days_since_last_data} days old (threshold: {cache_days_threshold}). Downloading fresh data...")
                else:
                    if verbose:
                        print("Cached data format is invalid. Downloading fresh data...")
            except Exception as e:
                print(f"Error checking cache: {e}. Downloading fresh data...")
        
        if need_fresh_data:
            if verbose:
                print(f"Downloading data for {len(symbols)} symbols from {self.start_date} to {self.end_date}...")
            
            try:
                data = yf.download(tickers=symbols, start=self.start_date, end=self.end_date, progress=verbose)
                data = data.stack()
                data.index.names = ['date', 'ticker']
                data.columns = data.columns.str.lower()
                
                # Add sector information
                ticker_sector_map = dict(zip(self.sp500_symbols['Symbol'], self.sp500_symbols['GICS Sector']))
                data = data.reset_index()
                data['sector'] = data['ticker'].map(ticker_sector_map)
                
                # Save to cache as CSV
                if use_cache:
                    try:
                        data.to_csv(cache_path, index=False)
                        if verbose:
                            print(f"Saved stock data to cache: {cache_path}")
                    except Exception as e:
                        print(f"Error saving data to cache: {e}")
                
                # Set the index back
                data = data.set_index(['date', 'ticker'])
                return data
            except Exception as e:
                print(f"Error downloading data: {e}")
                return pd.DataFrame()
    
    def calculate_indicators(self, data, use_cache=True, force_recalculate=False, verbose=True):
        """
        Calculate all technical indicators with a stable md5 cache key and incremental update.
        Expects MultiIndex ['date','ticker'] on input and returns the same.
        """
        import hashlib

        # Guards
        if data is None:
            print("Error: No data provided to calculate indicators. Please check your data source.")
            return pd.DataFrame()
        if data.empty:
            print("Error: No data available to calculate indicators. Please check your data source.")
            return pd.DataFrame()

        # Ensure MultiIndex ['date','ticker']
        if not isinstance(data.index, pd.MultiIndex) or set(data.index.names) != {'date', 'ticker'}:
            try:
                if 'date' in data.columns and 'ticker' in data.columns:
                    data = data.set_index(['date', 'ticker'])
                else:
                    raise ValueError("Data must be MultiIndex with ['date','ticker'] or contain those columns.")
            except Exception as e:
                print(f"Error: invalid index format for indicators: {e}")
                return pd.DataFrame()

        data = data.sort_index()

        # Stable cache filename via md5
        try:
            ix = data.index
            first = str(ix.get_level_values('date').min())
            last  = str(ix.get_level_values('date').max())
            n     = str(len(data))
            key   = f"{first}|{last}|{n}"
            data_hash = hashlib.md5(key.encode('utf-8')).hexdigest()
        except Exception:
            data_hash = hashlib.md5(str(pd.Timestamp.utcnow().value).encode('utf-8')).hexdigest()

        cache_filename = f"indicators_data_{data_hash}.pkl"
        cache_path = os.path.join(self.cache_dir, cache_filename)

        # Try cache load
        if use_cache and not force_recalculate and os.path.exists(cache_path):
            if verbose:
                print("Loading cached indicator data...")
            try:
                combined_data = pd.read_pickle(cache_path)
                if not isinstance(combined_data.index, pd.MultiIndex) or set(combined_data.index.names) != {'date','ticker'}:
                    if verbose:
                        print("Cached indicators have unexpected index format. Recalculating...")
                    raise ValueError("Bad cache format")

                latest_data_date = data.index.get_level_values('date').max()
                latest_cache_date = combined_data.index.get_level_values('date').max()

                if latest_cache_date >= latest_data_date:
                    if verbose:
                        print(f"Loaded indicator data from cache with {len(combined_data.columns)} columns.")
                        print(f"Cache is up to date (latest date: {pd.to_datetime(latest_cache_date).date()}).")
                    self.indicators = {
                        col: combined_data[col] for col in combined_data.columns
                        if col not in _NON_INDICATOR_COLS
                    }
                    return combined_data
                else:
                    if verbose:
                        print(f"Cache is outdated. Cache: {pd.to_datetime(latest_cache_date).date()} < Data: {pd.to_datetime(latest_data_date).date()}")
                        print("Calculating indicators for new data only...")

                    # Incremental compute
                    new_data = data[data.index.get_level_values('date') > latest_cache_date]
                    if new_data.empty:
                        if verbose:
                            print("No new data to process. Returning existing cache.")
                        return combined_data

                    new_data_reset = new_data.reset_index()
                    all_new_data = []
                    for ticker, group in tqdm(new_data_reset.groupby('ticker'), desc="Processing new data", disable=not verbose):
                        try:
                            latest_date = group['date'].max()
                            lookback_start = latest_date - pd.Timedelta(days=200)
                            historical_data = combined_data.loc[(slice(lookback_start, latest_date), ticker), :]

                            if len(historical_data) < 50 and verbose:
                                print(f"Warning: Limited historical data for {ticker} ({len(historical_data)} pts).")

                            group = group.set_index('date').sort_index()

                            # retain only raw inputs from cache
                            hist = historical_data.reset_index(level='ticker', drop=True).copy()
                            keep_cols = ['open','high','low','close','volume','adj close','sector','daily_return']
                            hist_raw = hist[[c for c in keep_cols if c in hist.columns]].copy()

                            base = pd.concat([hist_raw, group], axis=0)
                            base = base[~base.index.duplicated(keep='last')].sort_index()

                            ind_df = self._compute_single_stock_indicators(base)
                            new_dates = group.index
                            ind_df = ind_df.loc[ind_df.index.intersection(new_dates)]
                            ind_df['ticker'] = ticker
                            if 'sector' in base.columns:
                                ind_df['sector'] = base['sector'].reindex(ind_df.index).ffill().bfill()
                            all_new_data.append(ind_df.reset_index())

                        except Exception as e:
                            if verbose:
                                print(f"Error calculating indicators for {ticker}: {e}")
                            continue

                    if not all_new_data:
                        if verbose:
                            print("No new indicator rows produced. Returning existing cache.")
                        return combined_data

                    new_indicators = pd.concat(all_new_data, ignore_index=True).set_index(['date','ticker']).sort_index()
                    updated_data = pd.concat([combined_data, new_indicators], axis=0)
                    updated_data = updated_data[~updated_data.index.duplicated(keep='last')].sort_index()

                    if use_cache:
                        try:
                            updated_data.to_pickle(cache_path)
                            if verbose:
                                print(f"Updated indicator cache with {len(new_indicators)} new rows.")
                        except Exception as e:
                            if verbose:
                                print(f"Error saving updated indicators to cache: {e}")

                    self.indicators = {
                        col: updated_data[col] for col in updated_data.columns
                        if col not in _NON_INDICATOR_COLS
                    }
                    return updated_data

            except Exception as e:
                if verbose:
                    print(f"Error loading cached indicators: {e}. Calculating fresh indicators...")

        # Full calculation
        if verbose:
            print("Calculating all technical indicators from scratch...")

        data_reset = data.reset_index()
        all_data = []
        for ticker, group in tqdm(data_reset.groupby('ticker'), desc="Calculating indicators", disable=not verbose):
            try:
                group = group.set_index('date').sort_index()
                ind_df = self._compute_single_stock_indicators(group)
                ind_df['ticker'] = ticker
                ind_df['sector'] = group['sector'].iloc[0] if 'sector' in group.columns else None
                all_data.append(ind_df.reset_index())
            except Exception as e:
                if verbose:
                    print(f"Error calculating indicators for {ticker}: {e}")
                continue

        if not all_data:
            if verbose:
                print("Error: Failed to calculate indicators for any stock.")
            return pd.DataFrame()

        combined_data = pd.concat(all_data, ignore_index=True).set_index(['date','ticker']).sort_index()

        if use_cache:
            try:
                combined_data.to_pickle(cache_path)
                if verbose:
                    print(f"Saved indicator data to cache: {cache_path}")
            except Exception as e:
                if verbose:
                    print(f"Error saving indicators to cache: {e}")

        self.indicators = {
            col: combined_data[col] for col in combined_data.columns
            if col not in _NON_INDICATOR_COLS
        }
        return combined_data


    def _compute_single_stock_indicators(self, data):
        """
        Calculate technical indicators for a single stock.
        This is an optimized version of the _calculate_indicators method.
        
        Args:
            data (pd.DataFrame): DataFrame with price data for a single stock.
            
        Returns:
            pd.DataFrame: DataFrame with calculated indicators.
        """
        indicators = {}

        # Basic price/volume
        indicators['open'] = data['open']
        indicators['high'] = data['high']
        indicators['low'] = data['low']
        indicators['close'] = data['close']
        indicators['volume'] = data['volume']

        # Returns
        indicators['daily_return'] = data['close'].pct_change()
        indicators['weekly_return'] = data['close'].pct_change(5)
        indicators['monthly_return'] = data['close'].pct_change(21)

        # Helper function to safely compute indicators
        def safe_compute(key, func):
            try:
                val = func()
                if isinstance(val, pd.Series):
                    indicators[key] = val
                else:
                    # Skip non-Series returns silently
                    pass
            except Exception:
                # Skip errors silently
                pass

        # Moving Averages
        for period in [5, 10, 20, 50, 100, 200]:
            safe_compute(f'SMA_{period}', lambda p=period: data['close'].rolling(window=p).mean())
            safe_compute(f'EMA_{period}', lambda p=period: data['close'].ewm(span=p, adjust=False).mean())

        # RSI
        for period in [7, 14, 21]:
            safe_compute(f'RSI_{period}', lambda p=period: ta.momentum.RSIIndicator(data['close'], window=p).rsi())

        # MACD
        macd = ta.trend.MACD(data['close'])
        safe_compute('MACD', macd.macd)
        safe_compute('MACD_Signal', macd.macd_signal)
        safe_compute('MACD_Hist', macd.macd_diff)

        # Bollinger Bands
        for period in [10, 20, 50]:
            bb = ta.volatility.BollingerBands(data['close'], window=period)
            h = f'Bollinger_High_{period}'
            m = f'Bollinger_Mid_{period}'
            l = f'Bollinger_Low_{period}'
            safe_compute(h, bb.bollinger_hband)
            safe_compute(m, bb.bollinger_mavg)
            safe_compute(l, bb.bollinger_lband)
            if h in indicators and l in indicators:
                indicators[f'Bollinger_Width_{period}'] = indicators[h] - indicators[l]
                indicators[f'Bollinger_%B_{period}'] = (data['close'] - indicators[l]) / (indicators[h] - indicators[l])

        # ATR and ADX
        for period in [7, 14, 21]:
            safe_compute(f'ATR_{period}', lambda p=period: ta.volatility.AverageTrueRange(data['high'], data['low'], data['close'], window=p).average_true_range())
            adx = ta.trend.ADXIndicator(data['high'], data['low'], data['close'], window=period)
            safe_compute(f'ADX_{period}', adx.adx)
            safe_compute(f'+DI_{period}', adx.adx_pos)
            safe_compute(f'-DI_{period}', adx.adx_neg)

        # Volume indicators
        safe_compute('OBV', lambda: ta.volume.OnBalanceVolumeIndicator(data['close'], data['volume']).on_balance_volume())

        # Stochastic Oscillator
        for k in [5, 14, 21]:
            for d in [3, 5, 9]:
                stoch = ta.momentum.StochasticOscillator(data['high'], data['low'], data['close'], window=k, smooth_window=d)
                safe_compute(f'Stoch_K_{k}_{d}', stoch.stoch)
                safe_compute(f'Stoch_D_{k}_{d}', stoch.stoch_signal)

        # Williams %R
        for p in [7, 14, 21]:
            safe_compute(f'Williams_%R_{p}', lambda p=p: ta.momentum.WilliamsRIndicator(data['high'], data['low'], data['close'], lbp=p).williams_r())

        # Chaikin Money Flow and CCI
        for p in [10, 20, 50]:
            safe_compute(f'CMF_{p}', lambda p=p: ta.volume.ChaikinMoneyFlowIndicator(data['high'], data['low'], data['close'], data['volume'], window=p).chaikin_money_flow())
            safe_compute(f'CCI_{p}', lambda p=p: ta.trend.CCIIndicator(data['high'], data['low'], data['close'], window=p).cci())

        # Convert to DataFrame
        return pd.DataFrame(indicators)

    def generate_combinations(self, max_indicators=None, min_indicators=1):
        """Generate combinations of indicators with correct grouping (Bollinger, MACD, Stoch pairs)."""
        indicator_names = list(self.indicators.keys())
        grouped_indicators = []
        grouped_indicator_set = set()

        # Group: Bollinger by period (need High/Mid/Low)
        for period in [10, 20, 50]:
            high_key = f'Bollinger_High_{period}'
            mid_key  = f'Bollinger_Mid_{period}'
            low_key  = f'Bollinger_Low_{period}'
            trio = [k for k in [high_key, mid_key, low_key] if k in indicator_names]
            if len(trio) == 3:
                grouped_indicators.append(tuple(trio))
                grouped_indicator_set.update(trio)

        # RSI keep singly
        for period in [7, 14, 21]:
            rsi_key = f'RSI_{period}'
            if rsi_key in indicator_names:
                grouped_indicators.append(rsi_key)
                grouped_indicator_set.add(rsi_key)

        # MACD family (need at least MACD + Signal)
        macd_group = [c for c in ['MACD', 'MACD_Signal', 'MACD_Hist'] if c in indicator_names]
        if len(macd_group) >= 2:
            grouped_indicators.append(tuple(macd_group))
            grouped_indicator_set.update(macd_group)

        # Stochastic pairs by (k,d)
        for k in [5, 14, 21]:
            for d in [3, 5, 9]:
                k_name = f'Stoch_K_{k}_{d}'
                d_name = f'Stoch_D_{k}_{d}'
                if k_name in indicator_names and d_name in indicator_names:
                    grouped_indicators.append((k_name, d_name))
                    grouped_indicator_set.update([k_name, d_name])

        # ADX group (at least two of ADX/+DI/-DI) for p in [14,20]
        for period in [14, 20]:
            adx_key = f'ADX_{period}'
            plus_di_key = f'+DI_{period}'
            minus_di_key = f'-DI_{period}'
            comps = [c for c in [adx_key, plus_di_key, minus_di_key] if c in indicator_names]
            if len(comps) >= 2:
                grouped_indicators.append(tuple(comps))
                grouped_indicator_set.update(comps)

        # Add remaining ungrouped indicators (exclude raw price/metadata columns)
        for ind in indicator_names:
            if ind not in grouped_indicator_set and ind not in _NON_INDICATOR_COLS:
                grouped_indicators.append(ind)

        if max_indicators is None:
            max_indicators = len(grouped_indicators)

        combinations = []
        for n in range(min_indicators, min(max_indicators + 1, len(grouped_indicators) + 1)):
            print(f"Generating combinations of {n} indicators...")
            n_combinations = list(itertools.combinations(grouped_indicators, n))
            combinations.extend(n_combinations)
            print(f"Generated {len(n_combinations)} combinations of {n} indicators.")

        self.indicator_combinations = combinations
        print(f"Generated a total of {len(combinations)} combinations of indicators.")
        return combinations

    def _generate_signal(self, data, indicators_combo):
        """
        Generate trading signals based on indicator combination for a dataset.
        
        Args:
            data (pd.DataFrame or pd.Series): DataFrame with indicator data or single row.
            indicators_combo (tuple): Tuple of indicator names to use for signals.
            
        Returns:
            pd.Series: Trading signals (1 for buy, -1 for sell, 0 for no action).
        """
        # Handle single row case
        if isinstance(data, pd.Series):
            return self._generate_signal_single_row(data, indicators_combo)
        
        # Handle DataFrame case - apply signal generation to each row
        signals = []
        
        for idx, row in data.iterrows():
            signal = self._generate_signal_single_row(row, indicators_combo)
            signals.append(signal)
        
        # Return as pandas Series with the same index as the input data
        return pd.Series(signals, index=data.index)
    
    def _generate_signals_vectorized(self, data, indicators):
        """
        Backward-compat shim: route old callers to the new weighted generator.
        Uses self.indicator_weights and self._signal_params if present.
        """
        weights = getattr(self, 'indicator_weights', None)
        params  = getattr(self, '_signal_params', None)
        return self._generate_signals_vectorized_weighted(
            data,
            indicators,
            weights=weights,
            params=params,
        )

    def _generate_signals_vectorized_weighted(
    self,
    data,
    indicators,
    weights=None,
    params=None,
        ):
        """
        Weighted vectorized signal generator.
        - indicators: tuple/list of indicator names (flattened).
        - weights: pd.Series or dict mapping indicator->weight (>=0). If None, weight=1 for all.
        - params: dict of thresholds to tune. Defaults below if missing.

        Returns pd.Series of {-1,0,1}.
        """
        # Default thresholds / params (can be tuned later)
        P = {
            'rsi_buy': 30, 'rsi_sell': 70,
            'stoch_oversold': 20, 'stoch_overbought': 80,
            'adx_trend': 25,
            'bb_touch': True,      # use close<=low, close>=high
            'kc_touch': True,      # Keltner touch
            'dc_pullback': True,   # Donchian pullback style
            # extra thresholds for added indicators
            'cci_buy': 100, 'cci_sell': -100,
            'wr_buy': -80, 'wr_sell': -20,
            'ret_day': 0.02, 'ret_week': 0.05, 'ret_month': 0.10,
        }
        if params:
            P.update(params)

        idx = data.index
        n = len(idx)
        buy_sum  = np.zeros(n, dtype=float)
        sell_sum = np.zeros(n, dtype=float)

        # helper: add weighted vote
        def add_votes(mask_buy, mask_sell, w):
            if w <= 0:
                return
            if isinstance(mask_buy, pd.Series):
                mask_buy = mask_buy.values
            if isinstance(mask_sell, pd.Series):
                mask_sell = mask_sell.values
            if mask_buy.dtype != bool:
                mask_buy = mask_buy.astype(bool)
            if mask_sell.dtype != bool:
                mask_sell = mask_sell.astype(bool)
            buy_sum[mask_buy]  += w
            sell_sum[mask_sell] += w

        # Precompute useful shifts
        close = data['close'] if 'close' in data.columns else None
        macd  = data['MACD'] if 'MACD' in data.columns else None
        macds = data['MACD_Signal'] if 'MACD_Signal' in data.columns else None
        macd_prev  = macd.shift(1) if macd is not None else None
        macds_prev = macds.shift(1) if macds is not None else None

        # Prepare weight getter
        if weights is None:
            def wgt(name): return 1.0
        elif isinstance(weights, dict):
            def wgt(name): return float(weights.get(name, 0.0))
        elif isinstance(weights, pd.Series):
            def wgt(name): return float(weights.get(name, 0.0))
        else:
            def wgt(name): return 0.0  # unknown weight type

        # Iterate indicators once, build boolean masks, add weighted votes
        for ind in indicators:
            # allow families that resolve to multiple columns
            if ind not in data.columns and not (
                ind.startswith('Bollinger_') or
                ind.startswith('Keltner_') or
                ind.startswith('Donchian_') or
                ind.startswith('Stoch_K_') or
                ind.startswith('ADX_') or
                ind.startswith('+DI_') or
                ind.startswith('-DI_') or
                ind.startswith('Williams_%R_') or
                ind.startswith('CCI_') or
                ind.startswith('CMF_') or
                ind in ('OBV', 'daily_return', 'weekly_return', 'monthly_return')
            ):
                # skip things like 'sector' or unused columns
                continue

            w = wgt(ind)
            if w <= 0:
                continue

            lname = ind.lower()

            # ===== RSI_xx =====
            if lname.startswith('rsi_') and ind in data.columns and close is not None:
                buy  = (data[ind] < P['rsi_buy'])
                sell = (data[ind] > P['rsi_sell'])
                add_votes(buy, sell, w)
                continue

            # ===== SMA/EMA =====
            if (lname.startswith('sma_') or lname.startswith('ema_')) and ind in data.columns and close is not None:
                buy  = (close > data[ind]) & (close.shift(1) <= data[ind].shift(1))
                sell = (close < data[ind]) & (close.shift(1) >= data[ind].shift(1))
                add_votes(buy, sell, w)
                continue

            # ===== MACD crosses =====
            if ind in ('MACD', 'MACD_Signal') and (macd is not None) and (macds is not None):
                cross_up   = (macd > macds) & (macd_prev <= macds_prev)
                cross_down = (macd < macds) & (macd_prev >= macds_prev)
                add_votes(cross_up, cross_down, w)
                continue

            # ===== Bollinger bands =====
            if ind.startswith('Bollinger_') and close is not None:
                p = ind.split('_')[-1]
                low_k  = f'Bollinger_Low_{p}'
                high_k = f'Bollinger_High_{p}'
                if (low_k in data.columns) and (high_k in data.columns) and P['bb_touch']:
                    buy  = close <= data[low_k]
                    sell = close >= data[high_k]
                    add_votes(buy, sell, w)
                    continue

            # ===== Keltner channels =====
            if ind.startswith('Keltner_') and close is not None:
                p = ind.split('_')[-1]
                low_k  = f'Keltner_Low_{p}'
                high_k = f'Keltner_High_{p}'
                if (low_k in data.columns) and (high_k in data.columns) and P['kc_touch']:
                    buy  = close <= data[low_k]
                    sell = close >= data[high_k]
                    add_votes(buy, sell, w)
                    continue

            # ===== Donchian channels =====
            if ind.startswith('Donchian_') and close is not None:
                p = ind.split('_')[-1]
                low_k  = f'Donchian_Low_{p}'
                high_k = f'Donchian_High_{p}'
                if (low_k in data.columns) and (high_k in data.columns) and P['dc_pullback']:
                    buy  = close <= data[low_k]
                    sell = close >= data[high_k]
                    add_votes(buy, sell, w)
                    continue

            # ===== Stochastic pairs =====
            if ind.startswith('Stoch_K_'):
                try:
                    _, _, k, d = ind.split('_')  # Stoch_K_{k}_{d}
                    dname = f"Stoch_D_{k}_{d}"
                    if (ind in data.columns) and (dname in data.columns):
                        kser, dser = data[ind], data[dname]
                        cross_up   = (kser > dser) & (kser.shift(1) <= dser.shift(1))
                        cross_down = (kser < dser) & (kser.shift(1) >= dser.shift(1))
                        # OB/OS boosts
                        cross_up   = cross_up   | ((kser < P['stoch_oversold']) & (dser < P['stoch_oversold']))
                        cross_down = cross_down | ((kser > P['stoch_overbought']) & (dser > P['stoch_overbought']))
                        add_votes(cross_up, cross_down, w)
                        continue
                except Exception:
                    pass

            # ===== ADX with DI filter =====
            if ind.startswith('ADX_') and ind in data.columns:
                period = ind.split('_')[-1]
                plus_k, minus_k = f'+DI_{period}', f'-DI_{period}'
                if plus_k in data.columns and minus_k in data.columns:
                    strong = data[ind] > P['adx_trend']
                    buy  = strong & (data[plus_k] > data[minus_k])
                    sell = strong & (data[plus_k] < data[minus_k])
                    add_votes(buy, sell, w)
                    continue

            # ===== DI pair without ADX (lighter filter) =====
            if ind.startswith('+DI_'):
                period = ind.split('_')[-1]
                plus_k, minus_k = f'+DI_{period}', f'-DI_{period}'
                if plus_k in data.columns and minus_k in data.columns:
                    buy  = data[plus_k] > data[minus_k]
                    sell = data[plus_k] < data[minus_k]
                    add_votes(buy, sell, w)
                    continue

            # (Skip '-DI_' branch to avoid double-counting; handled when '+DI_' appears)

            # ===== CCI_p =====
            if ind.startswith('CCI_') and ind in data.columns:
                buy  = data[ind] > P['cci_buy']
                sell = data[ind] < P['cci_sell']
                add_votes(buy, sell, w)
                continue

            # ===== Williams %R_p =====
            if ind.startswith('Williams_%R_') and ind in data.columns:
                buy  = data[ind] < P['wr_buy']   # more oversold
                sell = data[ind] > P['wr_sell']  # more overbought
                add_votes(buy, sell, w)
                continue

            # ===== CMF_p =====
            if ind.startswith('CMF_') and ind in data.columns:
                buy  = data[ind] > 0
                sell = data[ind] < 0
                add_votes(buy, sell, w)
                continue

            # ===== OBV =====
            if ind == 'OBV' and ind in data.columns:
                d = data[ind].diff()
                buy  = d > 0
                sell = d < 0
                add_votes(buy, sell, w)
                continue

            # ===== Returns (momentum/mean-rev thresholds) =====
            if ind in ('daily_return', 'weekly_return', 'monthly_return') and ind in data.columns:
                if ind == 'daily_return':
                    buy  = data[ind] >  P['ret_day']
                    sell = data[ind] < -P['ret_day']
                elif ind == 'weekly_return':
                    buy  = data[ind] >  P['ret_week']
                    sell = data[ind] < -P['ret_week']
                else:
                    buy  = data[ind] >  P['ret_month']
                    sell = data[ind] < -P['ret_month']
                add_votes(buy, sell, w)
                continue

        # Final combine with tie handling:
        signal = np.where(buy_sum > sell_sum, 1, np.where(sell_sum > buy_sum, -1, 0))
        return pd.Series(signal, index=idx, dtype=int)

     
    def backtest_combination_vectorized(self, ticker_groups, combination, max_holding_period=10, transaction_cost_bps=10.0):
        """
        Vectorized backtest for a specific indicator combination across all stocks.
        Uses projection to needed columns and weighted signals (if self.indicator_weights present).

        Args:
            transaction_cost_bps: Round-trip cost in basis points (default 10 bps = 0.1%).
                                  Covers commission + slippage. Set to 0 to disable.
        """
        results = {
            'combination': combination,
            'num_trades': 0,
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'total_return': 0.0,
            'win_probability': 0.0,
            'average_profit': 0.0,
            'average_loss': 0.0,
            'largest_winning_trade': 0.0,
            'largest_losing_trade': 0.0,
            'avg_signal_duration': 0,
            'daily_return': 0.0,
            'weekly_return': 0.0,
            'monthly_return': 0.0,
            'overall_return': 0.0,
            'largest_return': 0.0,
            'stocks_traded': 0,
            'signals_generated': 0,
            'sharpe_ratio': 0.0,
            'sortino_ratio': 0.0,
            'max_drawdown': 0.0,
            'profit_factor': 0.0,
            'calmar_ratio': 0.0,
            'compounded_return': 0.0,
            'transaction_cost_bps': transaction_cost_bps,
            'indicators': combination
        }

        all_trades = []
        all_durations = []
        all_exit_dates = []
        stocks_with_trades = 0
        total_signals = 0

        # Flatten combo once
        flat_combo = []
        for x in combination:
            flat_combo.extend(list(x) if isinstance(x, tuple) else [x])

        # build weight subset if available
        weights_subset = None
        if hasattr(self, 'indicator_weights') and isinstance(self.indicator_weights, (pd.Series, dict)):
            if isinstance(self.indicator_weights, pd.Series):
                weights_subset = self.indicator_weights.reindex(flat_combo).fillna(0.0).to_dict()
            else:
                weights_subset = {k: self.indicator_weights.get(k, 0.0) for k in flat_combo}

        # params (thresholds) if tuned
        params = getattr(self, '_signal_params', None)

        # Convert bps → decimal once
        tx_cost = transaction_cost_bps / 10000.0

        for ticker, ticker_data in ticker_groups.items():
            if len(ticker_data) < 50:  # ensure enough data
                continue

            # projection
            needed_cols = ['close'] + [c for c in flat_combo if c in ticker_data.columns]
            td = ticker_data[needed_cols]

            try:
                signals = self._generate_signals_vectorized_weighted(
                    td,
                    tuple(flat_combo),
                    weights=weights_subset,
                    params=params
                )

                stock_result = self._run_vectorized_backtest_single_stock(
                    td, signals, max_holding_period, transaction_cost=tx_cost
                )
                if stock_result['has_trades']:
                    all_trades.extend(stock_result['trades'])
                    all_durations.extend(stock_result['durations'])
                    all_exit_dates.extend(stock_result['exit_dates'])
                    stocks_with_trades += 1
                total_signals += stock_result['signals']

            except Exception:
                continue

        # Aggregate
        if all_trades:
            trades_arr = np.array(all_trades)

            results['total_trades'] = len(all_trades)
            results['num_trades'] = len(all_trades) / stocks_with_trades if stocks_with_trades > 0 else 0

            winning_mask = trades_arr > 0
            losing_mask = ~winning_mask
            winning_trades = trades_arr[winning_mask]
            losing_trades = trades_arr[losing_mask]

            results['winning_trades'] = int(winning_mask.sum())
            results['losing_trades'] = int(losing_mask.sum())
            results['win_probability'] = float(winning_mask.mean())

            results['total_return'] = float(trades_arr.sum())
            results['average_profit'] = float(winning_trades.mean()) if len(winning_trades) else 0.0
            results['average_loss'] = float(losing_trades.mean()) if len(losing_trades) else 0.0

            results['largest_winning_trade'] = float(trades_arr.max())
            results['largest_losing_trade'] = float(trades_arr.min())

            avg_duration = float(np.mean(all_durations)) if all_durations else 0.0
            results['avg_signal_duration'] = avg_duration

            avg_return = float(trades_arr.mean())
            results['daily_return'] = avg_return
            results['weekly_return'] = avg_return * 5
            results['monthly_return'] = avg_return * 21
            results['overall_return'] = float(trades_arr.sum())
            results['largest_return'] = results['largest_winning_trade']
            results['stocks_traded'] = stocks_with_trades
            results['signals_generated'] = int(total_signals)

            # ── Risk-adjusted metrics ─────────────────────────────────────────────
            std = float(trades_arr.std())
            if std > 0:
                # Per-trade Sharpe, annualized using average holding period
                periods_per_year = 252.0 / max(avg_duration, 1.0)
                results['sharpe_ratio'] = (avg_return / std) * np.sqrt(periods_per_year)

                # Sortino: only penalize downside deviation
                downside = trades_arr[trades_arr < 0]
                if len(downside) > 1:
                    downside_std = float(downside.std())
                    if downside_std > 0:
                        results['sortino_ratio'] = (avg_return / downside_std) * np.sqrt(periods_per_year)

            # Compounded return — what $1 would become if reinvested every trade.
            # This is the honest "portfolio return" metric, vs `overall_return` which
            # is the SUM of all trade returns across all stocks (a statistical aggregate).
            compounded = float(np.prod(1.0 + trades_arr) - 1.0)
            results['compounded_return'] = compounded

            # Max drawdown — proper % drawdown on compounded equity curve.
            # Previous version used cumsum which produced unrealistic numbers (-37.83
            # for 70k trades). Now uses cumprod and expresses DD as % loss from peak.
            if len(all_exit_dates) == len(all_trades):
                exit_dates_arr = np.array(all_exit_dates)
                order = np.argsort(exit_dates_arr)
                sorted_returns = trades_arr[order]
                equity_curve = np.cumprod(1.0 + sorted_returns)
                running_max = np.maximum.accumulate(equity_curve)
                # DD as percent loss from running peak
                pct_drawdowns = (equity_curve - running_max) / running_max
                results['max_drawdown'] = float(pct_drawdowns.min())  # negative number, e.g. -0.28 = -28%

                # Calmar = annualized compound return / abs(max DD %)
                if results['max_drawdown'] < 0:
                    years = max(len(set(d.astype('datetime64[Y]') for d in exit_dates_arr)), 1)
                    annualized_compound = (1.0 + compounded) ** (1.0 / years) - 1.0
                    results['calmar_ratio'] = annualized_compound / abs(results['max_drawdown'])

            # Profit factor = gross profits / gross losses
            gross_loss = float(-losing_trades.sum()) if len(losing_trades) else 0.0
            gross_profit = float(winning_trades.sum()) if len(winning_trades) else 0.0
            if gross_loss > 0:
                results['profit_factor'] = gross_profit / gross_loss

        return results

    def _process_single_stock(self, ticker_data_tuple):
        """Process a single stock for backtesting.
        
        Args:
            ticker_data_tuple (tuple): Tuple containing (ticker, ticker_data).
            
        Returns:
            dict: Dictionary with trade results or None if error.
        """
        ticker, ticker_data = ticker_data_tuple
        start_time = time.time()
        
        # Skip if we don't have enough data
        if len(ticker_data) < 20:
            return None
        
        try:
            # Generate signals for the entire ticker dataset at once
            ticker_signals_series = self._generate_signal(ticker_data, self._current_combination)
            
            # Validate that we got a proper Series
            if not isinstance(ticker_signals_series, pd.Series):
                return None
            
            # Ensure the Series has the same length as ticker_data
            if len(ticker_signals_series) != len(ticker_data):
                return None
            
            # Process the signals
            in_position = False
            entry_price = 0
            entry_date = None
            entry_index = 0
            trades = []
            signal_durations = []
            ticker_signals = 0
            
            # Sort data by date
            ticker_data = ticker_data.sort_index(level='date')
            
            # Iterate through each day with pre-computed signals
            for i, (date_idx, row) in enumerate(ticker_data.iterrows()):
                # Make sure row is a Series, not an int
                if not isinstance(row, pd.Series):
                    continue
                    
                # Get the signal for this row with bounds checking
                try:
                    signal = ticker_signals_series.iloc[i]
                except (IndexError, AttributeError):
                    signal = 0
                
                # Count non-zero signals
                if signal != 0:
                    ticker_signals += 1
                
                # Handle entry signal
                if signal == 1 and not in_position:
                    in_position = True
                    entry_price = row['close']
                    entry_date = date_idx[0]  # date is a tuple (date, ticker)
                    entry_index = i
                
                # Handle exit signal - either explicit sell signal or time-based exit
                elif ((signal == -1) or 
                    (in_position and i - entry_index >= self._max_holding_period)) and in_position:
                    # Only exit if we have a valid entry
                    if entry_price > 0 and entry_date is not None:
                        exit_price = row['close']
                        exit_date = date_idx[0]
                        
                        # Calculate trade result
                        trade_return = (exit_price / entry_price) - 1
                        duration = (exit_date - entry_date).days
                        
                        trades.append(trade_return)
                        signal_durations.append(duration)
                    
                    # Reset position
                    in_position = False
                    entry_price = 0
                    entry_date = None
                    entry_index = 0
            
            # Close any open positions at the end of the backtest period
            if in_position and entry_price > 0 and entry_date is not None:
                last_date_idx, last_row = list(ticker_data.iterrows())[-1]
                exit_price = last_row['close']
                exit_date = last_date_idx[0]
                
                # Calculate trade result
                trade_return = (exit_price / entry_price) - 1
                duration = (exit_date - entry_date).days
                
                trades.append(trade_return)
                signal_durations.append(duration)
            
            processing_time = time.time() - start_time
            
            return {
                'trades': trades,
                'durations': signal_durations,
                'signals': ticker_signals,
                'has_trades': len(trades) > 0,
                'processing_time': processing_time,
                'ticker': ticker
            }
        except Exception:
            return None
    
    def compute_indicator_scores(self, data, sample_ticker=None, lookahead=1, min_signals=50):
        """
        Score every indicator using a simple information-ratio-like proxy on a single ticker sample.
        Score = (mean next-returns after buy - mean next-returns after sell) / std(next-returns).
        Returns a pd.Series weights (>=0), normalized to sum=1 (only over indicators that fired enough).
        """
        if not isinstance(data.index, pd.MultiIndex) or set(data.index.names) != {'date', 'ticker'}:
            raise ValueError("Data must be MultiIndex ['date','ticker'].")

        tickers = list(data.index.get_level_values('ticker').unique())
        if not tickers:
            raise ValueError("No tickers available for scoring.")
        if sample_ticker is None:
            sample_ticker = tickers[0]

        df = data.xs(sample_ticker, level='ticker').sort_index().copy()
        if 'close' not in df.columns:
            raise ValueError("Missing 'close' for return computation.")

        # next-day (or lookahead) forward return
        fwd_ret = df['close'].pct_change(lookahead).shift(-lookahead)

        # Indicators to score = all columns except raw OHLCV/adj close/sector/returns
        drop_cols = {'open', 'high', 'low', 'close', 'volume', 'adj close', 'sector', 'daily_return', 'weekly_return', 'monthly_return'}
        candidate_cols = [c for c in df.columns if c not in drop_cols]

        scores = {}
        for col in candidate_cols:
            try:
                sig = self._generate_signals_vectorized(df[[*(set([col])|{'close'})]].copy(), (col,))
                # Long/short next returns
                long_mask  = (sig == 1)
                short_mask = (sig == -1)
                if long_mask.sum() + short_mask.sum() < min_signals:
                    continue
                long_mean  = fwd_ret[long_mask].mean()
                short_mean = fwd_ret[short_mask].mean()
                std_all    = fwd_ret.std(ddof=1)
                if pd.isna(long_mean) or pd.isna(short_mean) or std_all == 0 or pd.isna(std_all):
                    continue
                score = (float(long_mean) - float(short_mean)) / float(std_all)
                if np.isfinite(score):
                    # keep non-negative scores only; negatives add confusion for voting
                    scores[col] = max(0.0, score)
            except Exception:
                # silently skip indicators that fail
                continue

        if not scores:
            # Fallback: equal weights on everything (avoid crash)
            w = pd.Series(1.0, index=candidate_cols, dtype=float)
            return (w / w.sum())

        w = pd.Series(scores, dtype=float)
        w = w / w.sum()  # normalize to 1 over scored set
        return w

    def _run_vectorized_backtest_single_stock(self, data, signals, max_holding_period, transaction_cost=0.0):
        """
        TRULY vectorized per-ticker backtest. Uses NumPy throughout:
        - searchsorted to find exits
        - small greedy loop only over entry candidates (not bars)

        Replaces a previous Python loop that iterated bar-by-bar across all 2,500+ days,
        which was the dominant runtime cost (the GIL prevented parallel threads from
        actually overlapping).

        Args:
            transaction_cost: Round-trip cost as a decimal (e.g. 0.001 = 10 bps).
        """
        result = {
            'trades': [],
            'durations': [],
            'exit_dates': [],
            'has_trades': False,
            'signals': 0,
        }

        signal_values = signals.values if hasattr(signals, 'values') else np.asarray(signals)
        close_values = data['close'].values
        dates = data.index.to_numpy()
        n = len(signal_values)

        result['signals'] = int((signal_values != 0).sum())
        if n < 2:
            return result

        # All buy and sell candidate indices
        buy_positions = np.flatnonzero(signal_values == 1)
        if len(buy_positions) == 0:
            return result
        sell_positions = np.flatnonzero(signal_values == -1)

        # For each buy, find the index of the first sell strictly AFTER it
        if len(sell_positions) > 0:
            insertion = np.searchsorted(sell_positions, buy_positions, side='right')
            has_sell_after = insertion < len(sell_positions)
            # Use a safe index, then mask with the boolean
            safe_idx = np.clip(insertion, 0, len(sell_positions) - 1)
            next_sell = np.where(has_sell_after, sell_positions[safe_idx], n - 1)
        else:
            next_sell = np.full(len(buy_positions), n - 1, dtype=np.int64)

        # Time-based exit
        time_exit = np.minimum(buy_positions + max_holding_period, n - 1)
        # Actual exit is whichever comes first
        exits = np.minimum(next_sell, time_exit).astype(np.int64)

        # Greedy filter: skip buys that fire while still holding a previous position.
        # Tiny Python loop — runs only over candidate entries (usually a few hundred),
        # NOT over all 2,500 bars. This is the bottleneck reduction.
        valid_buys = []
        valid_exits = []
        last_exit = -1
        for i in range(len(buy_positions)):
            if buy_positions[i] > last_exit:
                valid_buys.append(buy_positions[i])
                valid_exits.append(exits[i])
                last_exit = exits[i]

        if not valid_buys:
            return result

        valid_buys = np.asarray(valid_buys, dtype=np.int64)
        valid_exits = np.asarray(valid_exits, dtype=np.int64)

        # Vectorized trade math
        entry_prices = close_values[valid_buys].astype(np.float64)
        exit_prices = close_values[valid_exits].astype(np.float64)
        trade_returns = (exit_prices / entry_prices) - 1.0 - transaction_cost

        entry_dates = dates[valid_buys]
        exit_dates = dates[valid_exits]
        try:
            durations = ((exit_dates - entry_dates) / np.timedelta64(1, 'D')).astype(int)
        except Exception:
            durations = np.zeros(len(valid_buys), dtype=int)

        result['trades'] = trade_returns.tolist()
        result['durations'] = durations.tolist()
        result['exit_dates'] = list(exit_dates)
        result['has_trades'] = True
        return result

    def _run_sequential_backtest_vectorized(self, ticker_groups, combinations, progress_interval=100, transaction_cost_bps=10.0):
        """
        Run vectorized backtest sequentially for each combination.

        Args:
            ticker_groups (dict): Dictionary of ticker data grouped by ticker.
            combinations (list): List of indicator combinations.
            progress_interval (int, optional): Interval to print progress updates.
            transaction_cost_bps (float): Round-trip transaction cost in basis points.

        Returns:
            dict: Dictionary with backtest results.
        """
        results = {}
        total_combinations = len(combinations)
        start_time = time.time()
        last_update_time = start_time
        
        print(f"\n{'='*80}")
        print(f"Starting sequential vectorized backtest of {total_combinations} combinations...")
        print(f"{'='*80}")
        
        for i, combo in enumerate(combinations):
            try:
                # Print progress at intervals
                if (i + 1) % progress_interval == 0 or i == 0 or i == total_combinations - 1:
                    current_time = time.time()
                    elapsed = current_time - start_time
                    time_per_combo = elapsed / (i + 1) if i > 0 else 0
                    remaining = time_per_combo * (total_combinations - i - 1)
                    
                    # Calculate ETA
                    eta = datetime.datetime.now() + datetime.timedelta(seconds=remaining)
                    
                    # Format remaining time
                    hours, remainder = divmod(remaining, 3600)
                    minutes, seconds = divmod(remainder, 60)
                    
                    print(f"\nProgress: {i+1}/{total_combinations} combinations ({(i+1)/total_combinations*100:.1f}%)")
                    print(f"Elapsed: {elapsed:.1f}s | Remaining: {int(hours)}h {int(minutes)}m {int(seconds)}s")
                    print(f"ETA: {eta.strftime('%Y-%m-%d %H:%M:%S')}")
                    print(f"Currently testing: {combo}")
                    
                    # Calculate and print processing speed
                    if current_time - last_update_time > 0:
                        combos_since_last = progress_interval
                        speed = combos_since_last / (current_time - last_update_time)
                        print(f"Processing speed: {speed:.2f} combinations/second")
                        last_update_time = current_time
                
                # Run vectorized backtest for this combination
                result = self.backtest_combination_vectorized(
                    ticker_groups, combo, transaction_cost_bps=transaction_cost_bps
                )
                
                if result:
                    results[combo] = result
                    total_return = result.get('total_return', 0)
                    win_prob = result.get('win_probability', 0)

                    if total_return > 0 and win_prob > 0.5:
                        print(f"\n--- Promising strategy found ---")
                        print(f"Combination: {combo}")
                        print(f"Total Return: {total_return:.2%}")
                        print(f"Win Probability: {win_prob:.2%}")
                        print(f"Number of Trades: {result.get('total_trades', 0)}")
                        print(f"Average Duration (days): {result.get('avg_signal_duration', 0):.2f}")
                        print("------\n")
                else:
                    pass  # combo produced no trades
            except Exception as e:
                print(f"Error backtesting {i+1}/{total_combinations} {combo}: {str(e)}")
                continue
        
        print(f"\n{'='*80}")
        print(f"Completed sequential backtest of {len(results)}/{total_combinations} combinations")
        print(f"Total time: {time.time() - start_time:.2f} seconds")
        print(f"{'='*80}")
        
        return results
    
    def validate_and_prepare_combinations(self, data):
        """
        Validate combos quickly using the vectorized signal generator on a single-ticker slice.
        """
        valid_combinations = []
        invalid_combinations = []

        print("Validating indicator combinations...")

        if not getattr(self, 'indicator_combinations', None):
            print("No indicator combinations to validate. Generate combinations first.")
            return []

        available_columns = set(data.columns)

        # Choose one ticker with enough rows
        tickers = list(data.index.get_level_values('ticker').unique())
        if not tickers:
            print("No tickers in data.")
            return []
        sample_ticker = tickers[0]
        sample = data.xs(sample_ticker, level='ticker').sort_index()
        sample = sample.iloc[:300] if len(sample) > 300 else sample

        for combo in tqdm(self.indicator_combinations, desc="Validating combinations"):
            # Flatten nested tuples
            flat_combo = []
            for item in combo:
                if isinstance(item, tuple):
                    flat_combo.extend(item)
                else:
                    flat_combo.append(item)

            # Columns must exist (but allow family prefixes we resolve inside generator)
            family_prefix_ok = ('Bollinger_', 'Keltner_', 'Donchian_', 'Stoch_K_', 'ADX_')
            if not all((ind in available_columns) or ind.startswith(family_prefix_ok) for ind in flat_combo):
                invalid_combinations.append((combo, "One or more indicators not found in data"))
                continue

            # Try vectorized signals on the sample
            try:
                _ = self._generate_signals_vectorized(sample, tuple(flat_combo))  # shim redirects to weighted
                valid_combinations.append(tuple(flat_combo))
            except Exception as e:
                invalid_combinations.append((combo, str(e)))

        print(f"Validation complete. {len(valid_combinations)} valid combinations, {len(invalid_combinations)} invalid combinations.")
        if invalid_combinations:
            print("Sample invalid combos:")
            for c, err in invalid_combinations[:5]:
                print(f"  {c}: {err}")
            if len(invalid_combinations) > 5:
                print(f"  ... and {len(invalid_combinations) - 5} more.")

        self.indicator_combinations = valid_combinations
        return valid_combinations


    def _generate_signal_single_row(self, data_row, combination):
        """
        Single-row signal with buy/sell votes so later indicators don't overwrite earlier ones.
        """
        buy_votes = 0
        sell_votes = 0

        flat_combo = []
        for item in combination:
            if isinstance(item, tuple):
                flat_combo.extend(item)
            else:
                flat_combo.append(item)

        try:
            for indicator_item in flat_combo:
                if indicator_item not in data_row or pd.isna(data_row[indicator_item]):
                    continue
                val = data_row[indicator_item]

                # RSI_x
                if indicator_item.startswith('RSI_'):
                    if val < 35: buy_votes += 1
                    elif val > 65: sell_votes += 1

                # SMA/EMA
                elif indicator_item.startswith(('SMA_', 'EMA_')):
                    c = data_row.get('close', np.nan)
                    if not pd.isna(c):
                        if c > val: buy_votes += 1
                        elif c < val: sell_votes += 1

                # Bollinger bands using *_Low_p and *_High_p
                elif indicator_item.startswith('Bollinger_Low_'):
                    period = indicator_item.split('_')[-1]
                    high_k = f'Bollinger_High_{period}'
                    c = data_row.get('close', np.nan)
                    if not pd.isna(c) and high_k in data_row and not pd.isna(data_row[high_k]):
                        if c <= val * 1.02: buy_votes += 1
                        if c >= data_row[high_k] * 0.98: sell_votes += 1

                # MACD vs Signal
                elif indicator_item == 'MACD' and 'MACD_Signal' in data_row and not pd.isna(data_row['MACD_Signal']):
                    if val > data_row['MACD_Signal']: buy_votes += 1
                    elif val < data_row['MACD_Signal']: sell_votes += 1

                # ADX_p with DI
                elif indicator_item.startswith('ADX_'):
                    period = indicator_item.split('_')[-1]
                    plus_k  = f'+DI_{period}'
                    minus_k = f'-DI_{period}'
                    if plus_k in data_row and minus_k in data_row and not pd.isna(data_row[plus_k]) and not pd.isna(data_row[minus_k]) and not pd.isna(val):
                        if val > 25:
                            if data_row[plus_k] > data_row[minus_k]: buy_votes += 1
                            elif data_row[plus_k] < data_row[minus_k]: sell_votes += 1

            if buy_votes > sell_votes: return 1
            if sell_votes > buy_votes: return -1
            return 0

        except Exception:
            return 0

    def rank_signals_all_metrics(self, ascending_metrics=None, top_n=100):
        """
        Multi-metric ranking with per-metric ranks and average rank.
        """
        if not isinstance(self.results, pd.DataFrame) or self.results.empty:
            raise ValueError("No results to rank. Run backtest first.")

        results_df = self.results.copy()

        if 'sector_performance' in results_df.columns:
            sector_df = results_df['sector_performance'].apply(pd.Series)
            results_df = pd.concat([results_df.drop(columns=['sector_performance']), sector_df], axis=1)

        # Quality-first ranking: risk-adjusted metrics are weighted 2x.
        # Raw return metrics are noisy because they reward strategies with thousands
        # of marginal trades; Sharpe/Sortino/profit_factor reward consistent edges.
        metrics = [
            'sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'profit_factor',
            'win_probability', 'max_drawdown',
            'compounded_return', 'overall_return', 'average_profit',
        ]
        metric_weights = {
            'sharpe_ratio': 2.0,
            'sortino_ratio': 2.0,
            'calmar_ratio': 1.5,
            'profit_factor': 1.5,
            'win_probability': 1.5,
            'max_drawdown': 1.5,
            'compounded_return': 1.0,
            'overall_return': 0.5,  # de-weighted: noisy aggregate
            'average_profit': 1.0,
        }

        if ascending_metrics is None:
            ascending_metrics = {
                'overall_return': False,
                'compounded_return': False,
                'average_profit': False,
                'win_probability': False,
                # Risk-adjusted — higher is better
                'sharpe_ratio': False,
                'sortino_ratio': False,
                'calmar_ratio': False,
                'profit_factor': False,
                # max_drawdown is negative — higher (closer to 0) is better
                'max_drawdown': False,
            }

        for metric in metrics:
            if metric in results_df.columns:
                results_df[f'{metric}_rank'] = results_df[metric].rank(
                    ascending=ascending_metrics.get(metric, False), method='min'
                )
            else:
                # silently skip missing metric columns
                pass

        rank_cols = [f'{m}_rank' for m in metrics if f'{m}_rank' in results_df.columns]
        if rank_cols:
            # WEIGHTED composite rank — quality metrics (Sharpe etc.) get higher weight
            total_weight = sum(metric_weights.get(m, 1.0) for m in metrics if f'{m}_rank' in results_df.columns)
            weighted_sum = sum(
                results_df[f'{m}_rank'] * metric_weights.get(m, 1.0)
                for m in metrics if f'{m}_rank' in results_df.columns
            )
            results_df['avg_rank'] = weighted_sum / total_weight
            results_df = results_df.sort_values(by='avg_rank')
        else:
            pass

        # Drop duplicate metric profiles — keep only the first (best-ranked) combination
        # that produces each unique set of results. This removes noise from combinations
        # where one indicator adds nothing (e.g. RSI_7 + ATR_7 + Williams_%R_21 is
        # identical to RSI_7 + Williams_%R_21 because ATR alone has no crossover signal).
        dedup_cols = [m for m in metrics if m in results_df.columns]
        if dedup_cols:
            results_df = results_df.drop_duplicates(subset=dedup_cols, keep='first')

        return results_df.head(top_n)

    def rank_signals(self, metric='overall_return', ascending=False, top_n=None):
        """
        Rank signal combinations by a single metric.
        """
        if not isinstance(self.results, pd.DataFrame) or self.results.empty:
            raise ValueError("No results to rank. Run backtest first.")

        if metric not in self.results.columns:
            raise ValueError(f"Metric '{metric}' not found in results. Available: {list(self.results.columns)}")

        results_df = self.results.copy()

        if 'sector_performance' in results_df.columns:
            sector_df = results_df['sector_performance'].apply(pd.Series)
            results_df = pd.concat([results_df.drop(columns=['sector_performance']), sector_df], axis=1)

        ranked = results_df.sort_values(by=metric, ascending=ascending)
        if top_n is not None:
            return ranked.head(top_n)
        return ranked

    def print_average_statistics(self):
        """Print average statistics across all stocks and top combinations for different metrics."""
        if not isinstance(self.results, pd.DataFrame) or self.results.empty:
            print("No results available. Run backtest first.")
            return
            
        # Calculate averages across all stocks
        avg_trades = self.results['num_trades'].mean() if 'num_trades' in self.results.columns else 0
        avg_win_rate = self.results['win_probability'].mean() * 100 if 'win_probability' in self.results.columns else 0  # Convert to percentage
        avg_return = self.results['average_profit'].mean() * 100 if 'average_profit' in self.results.columns else 0  # Convert to percentage
        avg_signals = self.results['signals_generated'].mean() if 'signals_generated' in self.results.columns else 0
        
        # Print average statistics
        print(f"\nAverage across all stocks:")
        print(f"Average trades: {avg_trades:.2f}, {avg_win_rate:.2f}% win rate, {avg_return:.2f}% avg return, {avg_signals:.2f} signals")
        
        # Rank signals by different metrics and print top 5 for each
        metrics = [
            'daily_return', 'weekly_return', 'monthly_return', 'overall_return', 'win_probability'
        ]
        
        for metric in metrics:
            if metric in self.results.columns:
                ranked = self.rank_signals(metric=metric)
                print(f"\nTop 5 combinations by {metric}:")
                columns_to_show = [metric, 'win_probability', 'avg_signal_duration']
                columns_to_show = [col for col in columns_to_show if col in ranked.columns]
                print(ranked.head(5)[columns_to_show])

    def save_results(self, filename=None, top_n=None):
        """
        Save ranked results to CSV. Default: save ALL combinations.

        Args:
            top_n: If provided, keeps only the top N combinations. Defaults to all.
        """
        if not isinstance(self.results, pd.DataFrame) or self.results.empty:
            raise ValueError("No results to save. Run backtest first.")

        # Use a very large top_n to effectively save everything by default
        # (rank_signals_all_metrics applies its own dedup + ranking)
        effective_top_n = top_n if top_n is not None else len(self.results) + 1
        results_df = self.rank_signals_all_metrics(top_n=effective_top_n)

        if filename is None:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"indicator_backtest_results_{timestamp}.csv"
        if not filename.endswith('.csv'):
            filename += '.csv'

        filepath = os.path.join(self.data_dir, filename)
        results_df.to_csv(filepath, index=False)
        print(f"Results saved to {filepath} ({len(results_df)} combinations)")
        return filepath

    def analyze_sector_performance(self):
        """
        Aggregate backtest results by GICS sector.

        Joins the per-combination results DataFrame with the S&P 500 sector
        metadata and returns a summary ranked by average overall return.

        Returns:
            pd.DataFrame: One row per sector with mean return, win rate, and trade count.

        Raises:
            ValueError: If no backtest results are available yet.
        """
        if not isinstance(self.results, pd.DataFrame) or self.results.empty:
            raise ValueError("No results available. Run backtest first.")

        if not hasattr(self, 'sp500_symbols') or self.sp500_symbols.empty:
            raise ValueError("S&P 500 symbol/sector map not available.")

        # Build ticker → sector map
        sector_map = dict(zip(self.sp500_symbols['Symbol'], self.sp500_symbols['GICS Sector']))

        results = self.results.copy()

        # Each row in results represents one indicator combination across all stocks.
        # We attach the sector from the 'indicators' column if it contains a ticker,
        # otherwise we use the sector column when present, or skip gracefully.
        if 'sector' in results.columns:
            sector_col = results['sector'].map(sector_map).fillna(results['sector'])
        else:
            # Fall back: attach the dominant sector from sp500_symbols
            sector_col = pd.Series('Unknown', index=results.index)

        results['sector'] = sector_col

        # Group and aggregate
        agg = (
            results.groupby('sector')
            .agg(
                avg_overall_return=('overall_return', 'mean'),
                avg_win_probability=('win_probability', 'mean'),
                avg_total_trades=('total_trades', 'mean'),
                num_combinations=('overall_return', 'count'),
            )
            .sort_values('avg_overall_return', ascending=False)
            .reset_index()
        )

        return agg

    def _run_parallel_backtest(self, ticker_groups, combinations, max_workers=None, progress_interval=200, transaction_cost_bps=10.0):
        """
        Parallel backtest across combinations using ThreadPoolExecutor (lightweight, NumPy-friendly).
        Falls back to sequential on error.
        """
        import math

        results = {}
        total = len(combinations)
        if total == 0:
            return results

        if max_workers is None or max_workers <= 0:
            try:
                import multiprocessing
                # 2× cpu_count: NumPy releases the GIL so threads overlap I/O waits,
                # but too many threads cause context-switch overhead (5× was too high).
                max_workers = min(16, multiprocessing.cpu_count() * 2)
            except Exception:
                max_workers = 8

        start = time.time()
        last = start

        print(f"\n{'='*80}")
        print(f"Starting PARALLEL (threaded) backtest of {total} combinations with {max_workers} workers...")
        print(f"{'='*80}")

        def eval_combo(combo):
            # Use the current class settings (weights/params) and the fast vectorized path
            return combo, self.backtest_combination_vectorized(
                ticker_groups, combo, transaction_cost_bps=transaction_cost_bps
            )

        submitted = 0
        completed = 0

        try:
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futures = [ex.submit(eval_combo, c) for c in combinations]
                submitted = len(futures)

                for fut in as_completed(futures):
                    combo, result = fut.result()
                    results[combo] = result
                    completed += 1

                    # Throttled progress
                    if (completed % progress_interval == 0) or (completed == 1) or (completed == total):
                        now = time.time()
                        elapsed = now - start
                        rate = completed / elapsed if elapsed > 0 else 0.0
                        remaining = (total - completed) / rate if rate > 0 else math.inf
                        hrs, rem = divmod(int(remaining), 3600)
                        mins, secs = divmod(rem, 60)
                        print(f"\nProgress: {completed}/{total} combinations ({completed/total*100:.1f}%)")
                        print(f"Elapsed: {elapsed:.1f}s | Speed: {rate:.2f} combos/s | ETA: {hrs}h {mins}m {secs}s")
                        last = now

                    # Optional: live print interesting results
                    r = result
                    if r.get('win_probability', 0) > 0.6 and r.get('overall_return', 0) > 0.1:
                        print(f"\n🔥 Promising: {combo}")
                        print(f"  Win rate: {r['win_probability']:.2f} | Return: {r['overall_return']:.4f}")
                        print(f"  Avg profit: {r['average_profit']:.4f} | Trades: {r['total_trades']}")

        except Exception as e:
            print(f"Parallel backtest encountered an error ({e}). Falling back to sequential.")
            # Fallback sequential
            for i, combo in enumerate(combinations, 1):
                results[combo] = self.backtest_combination_vectorized(
                    ticker_groups, combo, transaction_cost_bps=transaction_cost_bps
                )
                if (i % progress_interval == 0) or (i == 1) or (i == total):
                    elapsed = time.time() - start
                    print(f"Progress: {i}/{total} ({i/total*100:.1f}%) | Elapsed: {elapsed:.1f}s")

        print(f"\n{'='*80}")
        print(f"Completed backtest of {len(results)}/{total} combinations in {time.time() - start:.2f}s")
        print(f"{'='*80}")

        return results


    def run_backtest(self, data, max_indicators=None, min_indicators=None, parallel=False, max_workers=None, progress_interval=100, transaction_cost_bps=10.0):
        """
        Run backtest for all indicator combinations.
        Falls back to sequential if parallel path is not available.

        Args:
            transaction_cost_bps: Round-trip cost in basis points (default 10 bps = 0.1%).
                                  Models commission + slippage. Set to 0 for gross returns.
        """
        # Filter combinations based on min/max indicators
        if min_indicators is not None or max_indicators is not None:
            filtered = []
            for combo in self.indicator_combinations:
                if (min_indicators is not None and len(combo) < min_indicators):
                    continue
                if (max_indicators is not None and len(combo) > max_indicators):
                    continue
                filtered.append(combo)
            self.indicator_combinations = filtered

        # Validate and prepare combinations
        valid_combinations = self.validate_and_prepare_combinations(data)
        print(f"Backtesting {len(valid_combinations)} combinations...")

        # Group data by ticker once
        ticker_groups = {}
        for ticker in data.index.get_level_values('ticker').unique():
            ticker_groups[ticker] = data.xs(ticker, level='ticker').copy()

        # Choose execution path
        if parallel and hasattr(self, '_run_parallel_backtest') and callable(getattr(self, '_run_parallel_backtest')):
            results_dict = self._run_parallel_backtest(
                ticker_groups,
                valid_combinations,
                max_workers=max_workers,
                progress_interval=progress_interval,
                transaction_cost_bps=transaction_cost_bps,
            )
        else:
            if parallel:
                print("Parallel requested but not available; falling back to sequential vectorized backtest.")
            results_dict = self._run_sequential_backtest_vectorized(
                ticker_groups,
                valid_combinations,
                progress_interval=progress_interval,
                transaction_cost_bps=transaction_cost_bps,
            )

        # Collect results
        results_list = []
        for combo, result in results_dict.items():
            result['indicators'] = str(combo)
            results_list.append(result)

        self.results = pd.DataFrame(results_list)
        return self.results

    # ─────────────────────────────────────────────────────────────────────────
    # Benchmark + walk-forward validation
    # ─────────────────────────────────────────────────────────────────────────

    def get_benchmark_return(self, symbol='SPY', start_date=None, end_date=None):
        """
        Buy-and-hold benchmark return over the backtest period.
        Used to compute alpha vs passive index investing.

        Returns:
            dict with 'total_return', 'annualized_return', 'sharpe_ratio', 'max_drawdown'
        """
        sd = start_date or self.start_date
        ed = end_date or self.end_date
        try:
            df = yf.download(symbol, start=sd, end=ed, progress=False, auto_adjust=True)
            if df is None or df.empty:
                return None
            # Handle yfinance's occasional multi-index columns
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            close = df['Close'].dropna()
            if len(close) < 2:
                return None

            total_return = float(close.iloc[-1] / close.iloc[0] - 1.0)
            daily_returns = close.pct_change().dropna().values
            years = len(daily_returns) / 252.0
            annualized = (1 + total_return) ** (1 / max(years, 0.01)) - 1 if years > 0 else 0.0

            sharpe = 0.0
            if daily_returns.std() > 0:
                sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)

            equity = np.cumprod(1 + daily_returns)
            running_max = np.maximum.accumulate(equity)
            max_dd = float((equity / running_max - 1.0).min())

            return {
                'symbol': symbol,
                'total_return': total_return,
                'annualized_return': float(annualized),
                'sharpe_ratio': float(sharpe),
                'max_drawdown': max_dd,
                'period_years': years,
            }
        except Exception as e:
            print(f"Benchmark fetch failed: {e}")
            return None

    def run_walk_forward_validation(
        self,
        data,
        train_ratio=0.7,
        top_n=20,
        rank_metric='sharpe_ratio',
        parallel=True,
        max_workers=None,
        transaction_cost_bps=10.0,
        min_indicators=1,
        max_indicators=3,
    ):
        """
        Train/test split validation to detect overfitting.

        1. Split data temporally: first `train_ratio` = in-sample, rest = out-of-sample.
        2. Run full backtest on in-sample data, rank by `rank_metric`.
        3. Run backtest on top_n combos only against out-of-sample data.
        4. Return comparison DataFrame with degradation flagged.

        Combos whose out-of-sample performance collapses are overfit.
        Combos that hold up are real edges.
        """
        if data is None or data.empty:
            raise ValueError("No data provided to walk-forward validation.")

        # Save state so we can restore after
        original_combinations = list(getattr(self, 'indicator_combinations', []))
        original_results = self.results.copy() if isinstance(self.results, pd.DataFrame) else None

        try:
            # Split temporally
            all_dates = sorted(data.index.get_level_values('date').unique())
            split_idx = int(len(all_dates) * train_ratio)
            split_date = all_dates[split_idx]

            train_data = data[data.index.get_level_values('date') < split_date]
            test_data = data[data.index.get_level_values('date') >= split_date]

            print(f"\n{'='*80}")
            print(f"WALK-FORWARD VALIDATION")
            print(f"{'='*80}")
            print(f"Train: {all_dates[0].date()} → {split_date.date()} ({len(train_data.index.get_level_values('date').unique())} days)")
            print(f"Test:  {split_date.date()} → {all_dates[-1].date()} ({len(test_data.index.get_level_values('date').unique())} days)")

            # ── In-sample backtest ───────────────────────────────────────────
            print(f"\n[1/2] Running IN-SAMPLE backtest on {len(self.indicator_combinations)} combinations...")
            self.indicator_combinations = list(original_combinations)
            self.run_backtest(
                train_data,
                max_indicators=max_indicators,
                min_indicators=min_indicators,
                parallel=parallel,
                max_workers=max_workers,
                transaction_cost_bps=transaction_cost_bps,
            )
            in_sample_results = self.results.copy()

            # Pick top N by rank metric
            if rank_metric not in in_sample_results.columns:
                print(f"Warning: '{rank_metric}' not found, using 'overall_return' instead.")
                rank_metric = 'overall_return'
            top_combos_df = in_sample_results.nlargest(top_n, rank_metric)
            top_combos = top_combos_df['combination'].tolist()
            print(f"\nSelected top {len(top_combos)} combinations by {rank_metric}.")

            # ── Out-of-sample backtest on the top combos only ────────────────
            print(f"\n[2/2] Running OUT-OF-SAMPLE backtest on {len(top_combos)} top combinations...")
            self.indicator_combinations = top_combos
            self.run_backtest(
                test_data,
                max_indicators=max_indicators,
                min_indicators=min_indicators,
                parallel=parallel,
                max_workers=max_workers,
                transaction_cost_bps=transaction_cost_bps,
            )
            oos_results = self.results.copy()

            # ── Merge for comparison ─────────────────────────────────────────
            metrics_to_compare = [
                'overall_return', 'win_probability', 'sharpe_ratio',
                'sortino_ratio', 'max_drawdown', 'profit_factor', 'total_trades'
            ]
            metrics_present = [m for m in metrics_to_compare if m in in_sample_results.columns and m in oos_results.columns]

            is_subset = in_sample_results[in_sample_results['combination'].isin(top_combos)][['combination'] + metrics_present].copy()
            is_subset = is_subset.rename(columns={m: f'is_{m}' for m in metrics_present})

            oos_subset = oos_results[['combination'] + metrics_present].copy()
            oos_subset = oos_subset.rename(columns={m: f'oos_{m}' for m in metrics_present})

            merged = is_subset.merge(oos_subset, on='combination', how='inner')

            # Degradation flag: combos where OOS Sharpe < 50% of IS Sharpe = likely overfit
            if 'is_sharpe_ratio' in merged.columns and 'oos_sharpe_ratio' in merged.columns:
                merged['sharpe_degradation'] = merged['oos_sharpe_ratio'] - merged['is_sharpe_ratio']
                merged['is_robust'] = (
                    (merged['oos_sharpe_ratio'] > 0.5 * merged['is_sharpe_ratio'].abs()) &
                    (merged['oos_sharpe_ratio'] > 0)
                )

            print(f"\n{'='*80}")
            print(f"WALK-FORWARD SUMMARY")
            print(f"{'='*80}")
            if 'is_robust' in merged.columns:
                n_robust = int(merged['is_robust'].sum())
                print(f"Robust combinations (OOS holds up): {n_robust}/{len(merged)} ({n_robust/max(len(merged),1)*100:.1f}%)")
            if 'is_sharpe_ratio' in merged.columns and 'oos_sharpe_ratio' in merged.columns:
                print(f"Avg in-sample Sharpe:     {merged['is_sharpe_ratio'].mean():.3f}")
                print(f"Avg out-of-sample Sharpe: {merged['oos_sharpe_ratio'].mean():.3f}")
                print(f"Avg degradation:          {merged['sharpe_degradation'].mean():.3f}")

            return merged

        finally:
            # Restore state
            self.indicator_combinations = original_combinations
            if original_results is not None:
                self.results = original_results


# Example usage
if __name__ == "__main__":
    # Initialize the combinator
    combinator = TechnicalIndicatorCombinator()
    
    # Download data for SPY
    data = combinator.download_data()
    
    # Calculate all indicators
    data_with_indicators = combinator.calculate_indicators(data)
    
    # Generate combinations (limit to 3 indicators for testing)
    combinator.generate_combinations(max_indicators=3, min_indicators=1)
    
    # Run backtest
    combinator.run_backtest(data_with_indicators, max_indicators=3, min_indicators=1)
    
    # Rank signals by different metrics
    daily_ranked = combinator.rank_signals(metric='daily_return')
    weekly_ranked = combinator.rank_signals(metric='weekly_return')
    monthly_ranked = combinator.rank_signals(metric='monthly_return')
    overall_ranked = combinator.rank_signals(metric='overall_return')
    win_prob_ranked = combinator.rank_signals(metric='win_probability')
    
    # Calculate averages across all stocks
    avg_trades = combinator.results['num_trades'].mean() if isinstance(combinator.results, pd.DataFrame) else 0
    avg_win_rate = combinator.results['win_probability'].mean() * 100 if isinstance(combinator.results, pd.DataFrame) else 0  # Convert to percentage
    avg_return = combinator.results['average_profit'].mean() * 100 if isinstance(combinator.results, pd.DataFrame) else 0  # Convert to percentage
    avg_signals = combinator.results['signals_generated'].mean() if isinstance(combinator.results, pd.DataFrame) else 0
    
    # Print average statistics
    print(f"\nAverage across all stocks:")
    print(f"Average trades: {avg_trades:.2f}, {avg_win_rate:.2f}% win rate, {avg_return:.2f}% avg return, {avg_signals:.2f} signals")
    
    # Print top 5 combinations for each metric
    print("\nTop 5 combinations by daily return:")
    print(daily_ranked.head(5)[["daily_return", "win_probability", "avg_signal_duration"]])
    
    print("\nTop 5 combinations by weekly return:")
    print(weekly_ranked.head(5)[["weekly_return", "win_probability", "avg_signal_duration"]])
    
    print("\nTop 5 combinations by monthly return:")
    print(monthly_ranked.head(5)[["monthly_return", "win_probability", "avg_signal_duration"]])
    
    print("\nTop 5 combinations by overall return:")
    print(overall_ranked.head(5)[["overall_return", "win_probability", "avg_signal_duration"]])
    
    print("\nTop 5 combinations by win probability:")
    print(win_prob_ranked.head(5)[["win_probability", "overall_return", "avg_signal_duration"]])
    
    # Save results
    combinator.save_results()
