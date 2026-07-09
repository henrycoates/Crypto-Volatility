"""
Aggregate 5-minute rolling predictions to daily vol forecasts.

Source: predictions from the main pipeline (run_pipeline.py must be run first).
  predictions/{SYMBOL}_predictions.parquet      -- full_ridge, har_ols, ...
  predictions/{SYMBOL}_garch_predictions.parquet -- garch

No-lookahead rule
-----------------
For each UTC calendar date d, the daily vol forecast is taken from the LAST
5-minute bar of date d (i.e. the 23:55 UTC bar).  Weights formed at the
close of day d use this forecast to size positions that earn returns on day d+1.

The 5-minute prediction at bar t is itself lookahead-free: it was produced by
a model trained exclusively on data up to t-STEP (rolling window) and uses
only features observable at t (past rolling RV, EWMA, semivariances).

Output: data/vol_forecasts.parquet
  [date, symbol, full_ridge, har_ols, har_log_ols, lhar_ridge, lhar_log_ridge, garch]
"""

import pandas as pd
from pathlib import Path

PRED_DIR = Path('predictions')
OUT_PATH = Path('data') / 'vol_forecasts.parquet'

RIDGE_COLS = {
    'y_full_ridge'    : 'full_ridge',
    'y_har_ols'       : 'har_ols',
    'y_har_log_ols'   : 'har_log_ols',
    'y_lhar_ridge'    : 'lhar_ridge',
    'y_lhar_log_ridge': 'lhar_log_ridge',
}
GARCH_COLS = {
    'y_garch': 'garch',
}


def _tz_naive(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_convert('UTC').dt.tz_localize(None)
    return s


def last_bar_of_day(df: pd.DataFrame, col_map: dict) -> pd.DataFrame:
    """Keep the last 5-minute bar per UTC calendar day, rename columns."""
    df = df.copy()
    df['open_time'] = _tz_naive(df['open_time'])
    df['date'] = df['open_time'].dt.date
    daily = (
        df.sort_values('open_time')
          .groupby('date')[list(col_map.keys())]
          .last()
          .reset_index()
    )
    daily['date'] = pd.to_datetime(daily['date'])
    return daily.rename(columns=col_map)


def load_symbol(symbol: str) -> pd.DataFrame | None:
    ridge_path = PRED_DIR / f'{symbol}_predictions.parquet'
    garch_path = PRED_DIR / f'{symbol}_garch_predictions.parquet'

    if not ridge_path.exists() or not garch_path.exists():
        return None

    ridge = pd.read_parquet(ridge_path, columns=['open_time'] + list(RIDGE_COLS))
    garch = pd.read_parquet(garch_path, columns=['open_time'] + list(GARCH_COLS))

    daily_ridge = last_bar_of_day(ridge, RIDGE_COLS)
    daily_garch = last_bar_of_day(garch, GARCH_COLS)

    merged = pd.merge(daily_ridge, daily_garch, on='date', how='inner')
    merged.insert(0, 'symbol', symbol)
    return merged


def main():
    symbols = sorted(p.name for p in Path('universe_5m').iterdir() if p.is_dir())
    print(f'Building daily vol forecasts from pipeline predictions ({len(symbols)} symbols)')
    print(f'Models: {list(RIDGE_COLS.values()) + list(GARCH_COLS.values())}\n')

    rows, missing = [], []
    for sym in symbols:
        df = load_symbol(sym)
        if df is None:
            missing.append(sym)
            print(f'  {sym}: SKIP (run run_pipeline.py first)')
            continue
        rows.append(df)
        print(f'  {sym}: {len(df)} days  '
              f'({df["date"].min().date()} -> {df["date"].max().date()})')

    if missing:
        print(f'\nMissing predictions for {len(missing)} symbol(s): {missing}')

    if not rows:
        raise RuntimeError('No predictions found. Run run_pipeline.py first.')

    combined = pd.concat(rows, ignore_index=True)

    Path('data').mkdir(exist_ok=True)
    combined.to_parquet(OUT_PATH, index=False)
    print(f'\nSaved {len(combined):,} rows -> {OUT_PATH}')
    print(f'Symbols: {combined["symbol"].nunique()}  |  '
          f'Columns: {combined.columns.tolist()}')


if __name__ == '__main__':
    main()
