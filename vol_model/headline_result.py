"""
Headline result: LHAR-log-ridge vs. GARCH(1,1), out-of-sample, 2026 only.

Every prediction in predictions/{SYM}_predictions.parquet is already
walk-forward out-of-sample (rolling-window CV, no lookahead — see
ridge_regression.py). This script just slices that OOS stream down to
calendar-year 2026, which is the most recent stretch nobody could have
tuned anything on, and reports how the QLIKE-targeted LHAR-ridge model
(lhar_log_ridge) stacks up against GARCH(1,1) across all 21 coins.

Usage
-----
  python vol_model/headline_result.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

SYMBOLS = [
    'ADAUSDT', 'APTUSDT', 'ARBUSDT', 'ATOMUSDT', 'AVAXUSDT',
    'BCHUSDT', 'BNBUSDT', 'BTCUSDT', 'DOGEUSDT', 'DOTUSDT',
    'ETHUSDT', 'INJUSDT', 'LINKUSDT', 'LTCUSDT', 'MATICUSDT',
    'NEARUSDT', 'OPUSDT', 'SOLUSDT', 'TRXUSDT', 'UNIUSDT',
    'XRPUSDT',
]

OOS_START = pd.Timestamp('2026-01-01')
SCALE = np.sqrt(252 * 24)

CHALLENGER = 'lhar_log_ridge'
BENCHMARK  = 'garch'


def _tz_naive(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_convert('UTC').dt.tz_localize(None)
    return s


def _qlike(y: np.ndarray, h: np.ndarray) -> float:
    h_var, y_var = h ** 2, y ** 2
    return float(np.mean(np.log(h_var) + y_var / h_var))


def _rmse(y: np.ndarray, h: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - h) ** 2))) * SCALE


def load_symbol(symbol: str) -> pd.DataFrame | None:
    ridge_path = Path('predictions') / f'{symbol}_predictions.parquet'
    garch_path = Path('predictions') / f'{symbol}_garch_predictions.parquet'
    if not ridge_path.exists() or not garch_path.exists():
        return None

    rdf = pd.read_parquet(ridge_path, columns=['open_time', 'y_true', f'y_{CHALLENGER}'])
    gdf = pd.read_parquet(garch_path, columns=['open_time', f'y_{BENCHMARK}'])
    rdf['open_time'] = _tz_naive(rdf['open_time'])
    gdf['open_time'] = _tz_naive(gdf['open_time'])

    df = pd.merge(rdf, gdf, on='open_time', how='inner').dropna()
    df = df[df['open_time'] >= OOS_START].reset_index(drop=True)
    return df if len(df) else None


def main():
    rows = []
    for sym in SYMBOLS:
        df = load_symbol(sym)
        if df is None:
            print(f'  {sym}: no 2026 predictions — skip')
            continue

        y = df['y_true'].values
        h_c = df[f'y_{CHALLENGER}'].values
        h_b = df[f'y_{BENCHMARK}'].values

        # common positive-forecast subsample (see vol_model/evaluate.py)
        ok = np.isfinite(h_c) & (h_c > 0) & np.isfinite(h_b) & (h_b > 0)
        if ok.sum() == 0:
            continue

        rows.append(dict(
            symbol=sym,
            n=int(ok.sum()),
            rmse_challenger=_rmse(y[ok], h_c[ok]),
            rmse_benchmark=_rmse(y[ok], h_b[ok]),
            qlike_challenger=_qlike(y[ok], h_c[ok]),
            qlike_benchmark=_qlike(y[ok], h_b[ok]),
        ))

    tbl = pd.DataFrame(rows).set_index('symbol')
    if tbl.empty:
        print('No overlapping 2026 predictions found for any symbol. '
              'Run run_pipeline.py first.')
        return

    print(f'\nOOS 2026 comparison — {CHALLENGER} vs {BENCHMARK} ({len(tbl)} coins)\n')
    print(tbl.round(4).to_string())

    out = Path('results')
    out.mkdir(exist_ok=True)
    tbl.round(6).to_csv(out / 'headline_oos_2026.csv')

    # equal-weight across coins
    rmse_c, rmse_b   = tbl['rmse_challenger'].mean(),  tbl['rmse_benchmark'].mean()
    qlike_c, qlike_b = tbl['qlike_challenger'].mean(), tbl['qlike_benchmark'].mean()
    rmse_win  = (tbl['rmse_challenger']  < tbl['rmse_benchmark']).sum()
    qlike_win = (tbl['qlike_challenger'] < tbl['qlike_benchmark']).sum()

    rmse_pct  = (rmse_b - rmse_c) / rmse_b * 100
    qlike_gap = qlike_b - qlike_c   # positive = challenger more negative = better

    print(f'\n{"="*70}')
    print(f'  Mean RMSE   ({CHALLENGER}) = {rmse_c:.4f}   vs   ({BENCHMARK}) = {rmse_b:.4f}'
          f'   ({rmse_pct:+.1f}%,  wins {rmse_win}/{len(tbl)} coins)')
    print(f'  Mean QLIKE  ({CHALLENGER}) = {qlike_c:.4f}   vs   ({BENCHMARK}) = {qlike_b:.4f}'
          f'   (gap={qlike_gap:+.4f},  wins {qlike_win}/{len(tbl)} coins)')
    print(f'{"="*70}')
    print(f'\nTAGLINE: LHAR-ridge (QLIKE-optimised, log-space + Jensen correction) '
          f'beat GARCH(1,1) by {rmse_pct:.1f}% RMSE and {qlike_gap:+.3f} QLIKE '
          f'over OOS 2026 ({rmse_win}/{len(tbl)} coins on RMSE, '
          f'{qlike_win}/{len(tbl)} on QLIKE).')


if __name__ == '__main__':
    main()
