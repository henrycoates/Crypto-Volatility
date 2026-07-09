"""
Step 1: Feature engineering for BTCUSDT 5m data.

Computes:
  - log returns
  - rolling realised volatility at 1h / 4h / 1d / 1w horizons (features)
  - EWMA volatility at matching spans (features) — EWMA is taken of
    log-variance, not raw variance, so a single outlier return doesn't
    dominate the smoothed estimate the way it would under a plain
    RiskMetrics-style EWMA of r^2
  - price-deviation features: signed and absolute distance of the current
    log-price from its own EWMA (a cheap trend/momentum proxy — vol tends
    to be elevated both when price is running away from trend and, more so,
    when it's doing so to the downside)
  - range-position features: where the current price sits within its
    rolling [min, max] range, both directionally (near the high vs the low)
    and as a symmetric "how close to either extreme" measure — vol is
    typically elevated near local price extremes, especially on the way
    down (leverage effect)
  - forecast-error-feedback features: rolling mean (bias) and rolling
    mean-abs (shock magnitude) of the naive RW forecast's own recent,
    fully-resolved error — the same feedback signal a GARCH filter derives
    from its own residuals, exposed here as an explicit rolling-ridge feature
  - forward 1h realised volatility (target)

Output: features/BTCUSDT_features.parquet
"""

import argparse
import numpy as np
import pandas as pd
import polars as pl
from pathlib import Path
BARS_PER_HOUR = 12          # 60 min / 5 min per bar
EPS = 1e-12

COL_NAMES = [
    'open_time', 'open', 'high', 'low', 'close', 'volume',
    'close_time', 'quote_volume', 'trades',
    'taker_buy_base', 'taker_buy_quote', 'ignore',
]

# rolling window sizes and EWMA spans (in 5m bars)
WINDOWS = {
    '1h':  BARS_PER_HOUR,
    '4h':  4  * BARS_PER_HOUR,
    '1d':  24 * BARS_PER_HOUR,
    '1w':  7  * 24 * BARS_PER_HOUR,
}

# price-deviation-from-trend spans: fast (1h) and medium (1d) horizons
PX_DEV_TAGS = ['1h', '1d']

# rolling-range spans: medium (1d) and long (1w) — captures "near a local
# high/low" regimes rather than 5-min microstructure noise
RANGE_TAGS = ['1d', '1w']

# forecast-error-feedback spans: fast (4h, GARCH-like immediacy) and
# medium (1d, recent-bias context)
ERR_TAGS = ['4h', '1d']


def load_symbol(symbol: str) -> pd.DataFrame:
    data_dir = Path('universe_5m') / symbol
    files = sorted(data_dir.glob('*.parquet'))
    if not files:
        raise FileNotFoundError(f"No parquet files found for {symbol}")

    frames = []
    for f in files:
        df = pl.read_parquet(f)
        df.columns = COL_NAMES
        # cast all columns to Float64 to handle schema drift across monthly files
        df = df.with_columns([pl.col(c).cast(pl.Float64) for c in COL_NAMES])
        frames.append(df)

    df = (
        pl.concat(frames)
        .sort('open_time')
        .select(['open_time', 'close_time', 'close'])
        .to_pandas()
    )

    df['open_time']  = pd.to_datetime(df['open_time'],  unit='ms', utc=True)
    df['close_time'] = pd.to_datetime(df['close_time'], unit='ms', utc=True)
    df = df.set_index('open_time').sort_index()
    df = df[~df.index.duplicated(keep='first')]
    return df


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    r2 = df['log_return'] ** 2

    # past rolling RV (sqrt of sum of squared log returns)
    for tag, w in WINDOWS.items():
        df[f'rv_{tag}'] = np.sqrt(r2.rolling(w, min_periods=w).sum())

    # EWMA volatility = sqrt(exp(EWMA of log-variance)), alpha = 2/(span+1).
    # Smoothing in log space (rather than a plain EWMA of r^2) keeps a single
    # extreme 5-min return from spiking the whole vol estimate.
    log_r2 = np.log(r2.clip(lower=EPS))
    for tag, w in WINDOWS.items():
        ewma_log_var = log_r2.ewm(span=w, adjust=False).mean()
        df[f'ewma_vol_{tag}'] = np.sqrt(np.exp(ewma_log_var))

    # price deviation from trend: log(close) - EWMA(log(close)).
    # Signed version captures rally vs. crash direction; abs version captures
    # magnitude of dislocation regardless of direction.
    log_close = np.log(df['close'])
    for tag in PX_DEV_TAGS:
        w = WINDOWS[tag]
        ewma_log_close = log_close.ewm(span=w, adjust=False).mean()
        px_dev = log_close - ewma_log_close
        df[f'px_dev_{tag}']     = px_dev
        df[f'abs_px_dev_{tag}'] = px_dev.abs()

    # rolling range position: where price sits within its trailing [min, max].
    # range_pos in [0, 1]: 0 = at the rolling low, 1 = at the rolling high.
    # range_extreme in [0, 1]: 0 = mid-range, 1 = at either extreme (folded,
    # symmetric — vol tends to be elevated near price extremes in general,
    # and range_pos alone lets Ridge additionally learn the asymmetric
    # "crashes are worse than rallies" leverage effect).
    for tag in RANGE_TAGS:
        w = WINDOWS[tag]
        roll_min = df['close'].rolling(w, min_periods=w).min()
        roll_max = df['close'].rolling(w, min_periods=w).max()
        denom = np.maximum(roll_max - roll_min, EPS)
        range_pos = (df['close'] - roll_min) / denom
        df[f'range_pos_{tag}']     = range_pos
        df[f'range_extreme_{tag}'] = (range_pos - 0.5).abs() * 2.0

    # forecast-error feedback: the naive "current RV as forecast" (the `rw`
    # baseline) forecast rv_1h_fwd[t-12] using rv_1h[t-12]; by row t that
    # forecast has resolved, since rv_1h_fwd[t-12] == rv_1h[t] by
    # construction (both are RV over the same 12-bar window). So
    # rv_1h[t] - rv_1h[t-12] *is* that forecast's error, fully known at t —
    # no lookahead. Rolling mean gives direct feedback on recent bias
    # (running high/low), rolling abs-mean gives recent shock magnitude —
    # the same information a GARCH filter extracts from its own residuals,
    # exposed here as an explicit feature a linear model can weight.
    resolved_error = df['rv_1h'].diff(BARS_PER_HOUR)
    for tag in ERR_TAGS:
        w = WINDOWS[tag]
        df[f'err_mean_{tag}']     = resolved_error.rolling(w, min_periods=w).mean()
        df[f'err_abs_mean_{tag}'] = resolved_error.abs().rolling(w, min_periods=w).mean()

    # target: forward 1h RV
    # rv_1h_fwd[t] = sqrt(r[t+1]^2 + ... + r[t+12]^2)
    df['rv_1h_fwd'] = (
        np.sqrt(r2.rolling(BARS_PER_HOUR, min_periods=BARS_PER_HOUR).sum())
        .shift(-BARS_PER_HOUR)
    )

    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbol', default='BTCUSDT')
    symbol = ap.parse_args().symbol.upper()

    print(f"Loading {symbol} 5m data ...")
    df = load_symbol(symbol)
    print(f"  {len(df):,} bars  |  {df.index.min()}  ->  {df.index.max()}")

    # warn about unexpected gaps
    expected_freq = pd.Timedelta('5min')
    gaps = df.index.to_series().diff()
    large_gaps = gaps[gaps > expected_freq * 2].dropna()
    if len(large_gaps):
        print(f"  Warning: {len(large_gaps)} gaps > 10 min detected")

    print("Computing features ...")
    df = compute_features(df)

    # drop warm-up rows (1w window + 1 forward window)
    df_clean = df.dropna(subset=['rv_1w', 'rv_1h_fwd'])
    print(f"  {len(df_clean):,} complete rows after warm-up / forward-window trim")

    out_dir = Path('features')
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f'{symbol}_features.parquet'
    df_clean.reset_index().to_parquet(out_path, index=False)
    print(f"  Saved -> {out_path}")

    print("\nDescriptive statistics:")
    display_cols = [
        'log_return',
        'rv_1h', 'rv_1d', 'rv_1w',
        'ewma_vol_1h', 'ewma_vol_1d',
        'px_dev_1h', 'abs_px_dev_1d',
        'range_pos_1d', 'range_extreme_1w',
        'rv_1h_fwd',
    ]
    print(df_clean[display_cols].describe().round(6).to_string())


if __name__ == '__main__':
    main()
