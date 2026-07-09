"""
Builds data/returns_5m.parquet from universe_5m/ raw klines.

Steps:
  1. Load close prices for all available symbols
  2. Compute log returns: log(close_t / close_{t-1})
  3. Align to a common timestamp index (union of all open_times)
  4. Forward-fill gaps up to 3 consecutive bars per symbol
  5. Drop symbols with >1% missing log_return after forward-filling
  6. Save [open_time, symbol, log_return, close] as parquet
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent   # project root
UNIVERSE_DIR = ROOT / 'universe_5m'
OUT_PATH = ROOT / 'data' / 'returns_5m.parquet'
MAX_FILL_BARS = 3
MISSING_THRESHOLD = 0.01  # drop if >1% missing after fill
EXCLUDE_SYMBOLS = {'MATICUSDT'}  # delisted


def load_symbol(symbol_dir: Path) -> pd.DataFrame | None:
    parquets = sorted(symbol_dir.glob('*.parquet'))
    if not parquets:
        return None

    frames = []
    for p in parquets:
        df = pd.read_parquet(p, columns=['column_1', 'column_5'])  # open_time, close
        df.columns = ['open_time', 'close']  # column_1=open_time, column_5=close
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    df['open_time'] = df['open_time'].astype('int64')
    df['close'] = df['close'].astype('float64')
    df = df.drop_duplicates('open_time').sort_values('open_time').reset_index(drop=True)
    return df


def main():
    symbol_dirs = [d for d in sorted(UNIVERSE_DIR.iterdir()) if d.name not in EXCLUDE_SYMBOLS]
    print(f"Found {len(symbol_dirs)} symbol directories (excluded: {EXCLUDE_SYMBOLS})")

    # --- load all symbols ---
    raw: dict[str, pd.DataFrame] = {}
    for sd in symbol_dirs:
        df = load_symbol(sd)
        if df is not None and len(df) > 0:
            raw[sd.name] = df
            print(f"  {sd.name}: {len(df):,} rows  "
                  f"{pd.to_datetime(df['open_time'].iloc[0], unit='ms', utc=True).date()} -> "
                  f"{pd.to_datetime(df['open_time'].iloc[-1], unit='ms', utc=True).date()}")

    # --- build common timestamp index ---
    all_times = sorted(set().union(*[set(df['open_time']) for df in raw.values()]))
    common_idx = pd.Index(all_times, name='open_time')
    print(f"\nCommon index: {len(common_idx):,} bars  "
          f"({pd.to_datetime(common_idx[0], unit='ms', utc=True)} -> "
          f"{pd.to_datetime(common_idx[-1], unit='ms', utc=True)})")

    # --- align, forward-fill, compute log returns ---
    records = []
    dropped = []

    for symbol, df in raw.items():
        s = df.set_index('open_time')['close'].reindex(common_idx)

        # forward-fill up to MAX_FILL_BARS consecutive NaN gaps
        s_filled = s.ffill(limit=MAX_FILL_BARS)

        # measure missing only during the symbol's active trading window
        first_valid = s_filled.first_valid_index()
        last_valid = s_filled.last_valid_index()
        active = s_filled.loc[first_valid:last_valid]
        missing_frac = active.isna().mean()
        if missing_frac > MISSING_THRESHOLD:
            dropped.append((symbol, missing_frac))
            continue

        log_ret = np.log(s_filled / s_filled.shift(1))

        out = pd.DataFrame({
            'open_time': common_idx,
            'symbol': symbol,
            'log_return': log_ret.values,
            'close': s_filled.values,
        })
        records.append(out)

    if dropped:
        print(f"\nDropped {len(dropped)} symbol(s) (>1% missing after fill):")
        for sym, frac in dropped:
            print(f"  {sym}: {frac:.2%} missing")

    result = pd.concat(records, ignore_index=True)
    result['open_time'] = result['open_time'].astype('int64')

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUT_PATH, index=False)

    # --- summary ---
    n_symbols = result['symbol'].nunique()
    n_rows = len(result)
    t_min = pd.to_datetime(result['open_time'].min(), unit='ms', utc=True)
    t_max = pd.to_datetime(result['open_time'].max(), unit='ms', utc=True)
    n_bars = result.groupby('symbol').size()

    print(f"\n{'='*55}")
    print(f"Output : {OUT_PATH}")
    print(f"Shape  : {n_rows:,} rows  x  {result.shape[1]} cols")
    print(f"Symbols: {n_symbols}")
    print(f"Range  : {t_min}  ->  {t_max}")
    print(f"Bars/symbol (min/max): {n_bars.min():,} / {n_bars.max():,}")
    print(f"Columns: {list(result.columns)}")
    print(f"{'='*55}")

    missing_ret = result['log_return'].isna().mean()
    print(f"NaN log_return: {missing_ret:.4%}  (first bar of each symbol expected)")


if __name__ == '__main__':
    main()
