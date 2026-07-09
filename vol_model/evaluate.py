"""
Step 5: Evaluation — QLIKE and RMSE.

Loss functions
--------------
  RMSE_vol  : sqrt(mean( (sigma - sigma_hat)^2 ))  in annualised-vol units
  QLIKE     : mean( log(h_hat) + sigma^2/h_hat )   in variance space
              (Patton 2011 strictly-proper loss; h = sigma_hat^2)

QLIKE is evaluated on the common subsample where every model produces a
strictly positive forecast.  This avoids the blow-up that occurs when linear
models (Ridge, OLS) predict negative or zero vol and the log term diverges.
RMSE is evaluated per-model on all rows with a non-NaN prediction.

Outputs
-------
  results/<SYMBOL>/loss_metrics.csv
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

SCALE = np.sqrt(252 * 24)   # annualise per-bar RV → per-year vol


# ── loss functions ────────────────────────────────────────────────────────────

def _qlike(y: np.ndarray, h: np.ndarray) -> float:
    """Mean QLIKE in variance space (Patton 2011). Expects h > 0."""
    h_var = h ** 2
    y_var = y ** 2
    return float(np.mean(np.log(h_var) + y_var / h_var))


def _rmse_vol(y: np.ndarray, h: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - h) ** 2))) * SCALE


# ── helpers ───────────────────────────────────────────────────────────────────

def _tz_naive(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_convert('UTC').dt.tz_localize(None)
    return s


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbol', default='BTCUSDT')
    symbol = ap.parse_args().symbol.upper()

    ridge_path = Path('predictions') / f'{symbol}_predictions.parquet'
    garch_path = Path('predictions') / f'{symbol}_garch_predictions.parquet'

    for p in (ridge_path, garch_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p} — run the earlier steps first.")

    rdf = pd.read_parquet(ridge_path)
    gdf = pd.read_parquet(garch_path)

    rdf['open_time'] = _tz_naive(rdf['open_time'])
    gdf['open_time'] = _tz_naive(gdf['open_time'])

    df = pd.merge(
        rdf,
        gdf[['open_time', 'y_garch']],
        on='open_time',
        how='inner',
    ).dropna().reset_index(drop=True)

    print(f"Evaluation rows: {len(df):,}  |  "
          f"{df['open_time'].min()} -> {df['open_time'].max()}")

    y = df['y_true'].values

    MODEL_COLS = {
        'rw'             : 'y_rw',
        'har_ols'        : 'y_har_ols',
        'lhar_ols'       : 'y_lhar_ols',
        'har_ridge'      : 'y_har_ridge',
        'lhar_ridge'     : 'y_lhar_ridge',
        'full_ridge'     : 'y_full_ridge',
        'har_log_ols'    : 'y_har_log_ols',
        'har_log_ridge'  : 'y_har_log_ridge',
        'lhar_log_ols'   : 'y_lhar_log_ols',
        'lhar_log_ridge' : 'y_lhar_log_ridge',
        'garch'          : 'y_garch',
    }
    preds = {name: df[col].values for name, col in MODEL_COLS.items()}

    # Common subsample for QLIKE: all models must produce a strictly positive
    # forecast.  Linear models (Ridge, OLS) can predict negative or zero vol;
    # the log term in QLIKE diverges to -inf / +inf for such rows.
    ok_qlike = np.ones(len(y), dtype=bool)
    for h in preds.values():
        ok_qlike &= np.isfinite(h) & (h > 0)
    print(f"QLIKE subsample: {ok_qlike.sum():,} / {len(y):,} rows "
          f"(all models forecast positive vol)")

    # ── Loss metrics ──────────────────────────────────────────────────────
    metric_rows = []
    for name, h in preds.items():
        ok_rmse = ~np.isnan(h)
        y_rmse,  h_rmse  = y[ok_rmse],  h[ok_rmse]
        y_qlike, h_qlike = y[ok_qlike], h[ok_qlike]
        metric_rows.append(dict(
            model=name,
            RMSE=_rmse_vol(y_rmse, h_rmse),
            QLIKE=_qlike(y_qlike, h_qlike),
        ))

    metrics = pd.DataFrame(metric_rows).set_index('model')
    print('\n-- Loss Metrics -------------------------------------------------')
    print(metrics.round(5).to_string())

    # ── Save ──────────────────────────────────────────────────────────────
    out = Path('results') / symbol
    out.mkdir(parents=True, exist_ok=True)
    metrics.round(6).to_csv(out / 'loss_metrics.csv')
    print(f'\nSaved -> results/{symbol}/loss_metrics.csv')


if __name__ == '__main__':
    main()
