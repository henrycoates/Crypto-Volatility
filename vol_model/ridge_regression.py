"""
Step 3: Ridge regression with rolling-window cross-validation.

Models fit on BTCUSDT 5m data, predicting rv_1h_fwd (next-1h realised vol).

Models
------
  har_ols        : OLS  on [rv_1h, rv_1d, rv_1w]                    (level)
  lhar_ols       : OLS  on [rs_neg/pos × 3 horizons]                (level)
  har_ridge      : Ridge on HAR features, alpha tuned by inner CV    (level)
  lhar_ridge     : Ridge on LHAR features                            (level)
  full_ridge     : Ridge on HAR+LHAR+EWMA+price-extreme+error-feedback
                   features                                          (level)
  har_log_ols    : OLS  on log-HAR features, target = log_rv_1h_fwd  (log)
  har_log_ridge  : Ridge on log-HAR features                         (log)
  lhar_log_ols   : OLS  on log-LHAR+price-extreme+error-feedback      (log)
  lhar_log_ridge : Ridge on log-LHAR+price-extreme+error-feedback     (log)
                   — the QLIKE-targeted headline model: leverage effect
                   comes from rs_neg/rs_pos (no GARCH asymmetry term
                   needed), error-feedback features (rolling mean/mean-abs
                   of the naive forecast's own recent resolved error) give
                   it direct feedback on recent misses the way a GARCH
                   filter gets from its own residuals, and log-space
                   regression + Jensen-corrected back-transform (see
                   rolling_predict_with_meta) avoids the systematic
                   underprediction that hurts QLIKE.
  rw             : Naive random-walk baseline (rv_1h as forecast)

Rolling scheme
--------------
  Train window : 1 year  (105,120 bars at 5-min)
  Step size    : 1 week  (2,016 bars)
  Alpha grid   : logspace(-3, 4, 15)
  Inner CV     : TimeSeriesSplit(n_splits=5) inside each train window

Output: predictions/BTCUSDT_predictions.parquet
"""

import argparse
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TRAIN_WINDOW = 12 * 24 * 365       # 1 year of 5m bars = 105,120
STEP         = 12 * 24 * 7         # 1 week             =   2,016
ALPHA_GRID   = np.logspace(-3, 4, 15)
CV_SPLITS    = 5

HAR_COLS  = ['rv_1h',  'rv_1d',  'rv_1w']
LHAR_COLS = ['rs_neg_1h', 'rs_pos_1h',
             'rs_neg_1d', 'rs_pos_1d',
             'rs_neg_1w', 'rs_pos_1w']

# price-deviation-from-trend + rolling-range-position features (Step 1):
# signed/abs distance from EWMA trend, and where price sits in its rolling
# range (directional + symmetric-extremity versions).
PRICE_EXTREME_COLS = [
    'px_dev_1h', 'abs_px_dev_1h', 'px_dev_1d', 'abs_px_dev_1d',
    'range_pos_1d', 'range_extreme_1d', 'range_pos_1w', 'range_extreme_1w',
]

# forecast-error-feedback features (Step 1): rolling mean / mean-abs of the
# naive RW forecast's own recently-resolved error. Only meaningful for the
# rolling-refit ridge models (the whole point is direct feedback on recent
# miss patterns) — deliberately left out of the plain har_ols/lhar_ols
# textbook baselines.
ERROR_FEEDBACK_COLS = ['err_mean_4h', 'err_abs_mean_4h', 'err_mean_1d', 'err_abs_mean_1d']

FULL_COLS = [
    'rv_1h', 'rv_4h', 'rv_1d', 'rv_1w',
    'ewma_vol_1h', 'ewma_vol_4h', 'ewma_vol_1d', 'ewma_vol_1w',
    'rs_neg_1h', 'rs_pos_1h',
    'rs_neg_1d', 'rs_pos_1d',
    'rs_neg_1w', 'rs_pos_1w',
] + PRICE_EXTREME_COLS + ERROR_FEEDBACK_COLS
HAR_LOG_COLS = ['log_rv_1h', 'log_rv_1d', 'log_rv_1w']


def make_log_lhar_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add log-semivariance columns (clipped to avoid -inf).

    Semivariance can be exactly 0 (all-same-sign returns in a short window,
    e.g. rs_neg_1h over just 12 bars) but the smallest real nonzero values
    are ~1e-6 to 1e-5. Clipping at 1e-10 (the previous floor) turns those
    rare zero windows into a ~-23 outlier, ~11 log-units below anything
    real, which gives a handful of training rows outsized leverage and
    blows up Ridge/OLS extrapolation on similar test rows. 1e-4 sits close
    to the real small-value range instead of miles below it.
    """
    eps = 1e-4
    for col in LHAR_COLS:
        df[f'log_{col}'] = np.log(df[col].clip(lower=eps))
    return df


LOG_LHAR_COLS = [f'log_{c}' for c in LHAR_COLS]

# headline QLIKE model: log-semivariances + price-extreme + error-feedback
# features — the leverage effect (via rs_neg/pos) plus a direct,
# GARCH-style feedback loop on the naive forecast's own recent error
LHAR_LOG_PLUS_COLS = LOG_LHAR_COLS + PRICE_EXTREME_COLS + ERROR_FEEDBACK_COLS


def _clone(est):
    """Lightweight clone without importing sklearn.base to avoid circular deps."""
    from sklearn.base import clone
    return clone(est)


def build_estimator(use_ridge: bool) -> Pipeline:
    if use_ridge:
        tscv = TimeSeriesSplit(n_splits=CV_SPLITS)
        reg  = RidgeCV(alphas=ALPHA_GRID, cv=tscv, fit_intercept=True)
    else:
        reg  = LinearRegression(fit_intercept=True)
    return Pipeline([('scaler', StandardScaler()), ('reg', reg)])


def selected_alphas(preds_meta: list) -> pd.Series:
    """Extract selected alpha from each Pipeline if it contains RidgeCV."""
    return [p.named_steps['reg'].alpha_ for p in preds_meta]


def feature_importance(fitted: list, cols: list) -> pd.Series:
    """
    Mean |coefficient| across rolling folds, on standardized-feature scale
    (each fold's Pipeline already standardizes X before the linear layer,
    so coefficients are directly comparable across features/folds without
    any further normalization). Sorted descending — this is what "explains"
    which features actually drive a model's forecasts.
    """
    coefs = np.array([f.named_steps['reg'].coef_ for f in fitted])
    mean_abs = np.abs(coefs).mean(axis=0)
    return pd.Series(mean_abs, index=cols).sort_values(ascending=False)


def rolling_predict_with_meta(
    X: np.ndarray,
    y: np.ndarray,
    estimator,
    log_target: bool = False,
) -> tuple[np.ndarray, list]:
    """
    Rolling-window predictions.  Fits estimator on each train window and
    predicts the next STEP bars.  Returns full-length array (NaN before
    first prediction) plus the list of fitted estimators for diagnostics.

    For log-target models, the back-transform exp(y_hat) recovers the
    conditional median, not the mean — that systematically underpredicts
    variance and inflates QLIKE (which punishes underprediction hard).  We
    apply a Jensen / smearing correction using the in-sample training
    residual variance: exp(y_hat + 0.5 * resid_var) recovers (approximately,
    under a lognormal residual assumption) the conditional mean instead.

    A handful of test rows land simultaneously at the extreme of several
    correlated features at once (e.g. worst-ever-in-a-year downside
    semivariance + price pinned at its rolling low) — combinations a linear
    model never saw jointly in training. It extrapolates those and produces
    nonsense: for log-target models, once exponentiated, predicted vol
    orders of magnitude above anything realistic; for level-target models
    (esp. unregularized OLS on collinear semivariance features), a
    near-zero or negative prediction that sends QLIKE's y^2/h^2 term
    towards +inf. Both are extrapolation artifacts, not real forecasts, so
    every model clips its raw prediction to the training target's own
    observed range first. We use the 1st/99th percentile rather than the
    true min/max: rv_1h_fwd can be *exactly* 0 in a genuinely flat 12-bar
    window, and clipping to a literal 0 floor does nothing to stop a
    near-zero prediction from wrecking QLIKE on a test row where the actual
    outcome wasn't flat. The percentile band still spans every real regime
    (including crashes) without anchoring on that one degenerate tail.
    """
    n = len(X)
    preds   = np.full(n, np.nan)
    fitted  = []

    for start in range(0, n - TRAIN_WINDOW, STEP):
        end_train = start + TRAIN_WINDOW
        end_pred  = min(end_train + STEP, n)

        X_tr, y_tr = X[start:end_train], y[start:end_train]
        X_pr       = X[end_train:end_pred]

        est = _clone(estimator)
        est.fit(X_tr, y_tr)
        lo, hi = np.percentile(y_tr, [1, 99])
        raw = np.clip(est.predict(X_pr), lo, hi)

        if log_target:
            resid_var = float(np.var(y_tr - est.predict(X_tr)))
            raw = np.exp(raw + 0.5 * resid_var)

        preds[end_train:end_pred] = raw
        fitted.append(est)

    return preds, fitted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbol', default='BTCUSDT')
    symbol = ap.parse_args().symbol.upper()

    src = Path('features') / f'{symbol}_har_features.parquet'
    print(f"Loading {src} ...")
    df = pd.read_parquet(src)
    print(f"  {len(df):,} rows  |  {df['open_time'].min()} -> {df['open_time'].max()}")

    df = make_log_lhar_cols(df)
    df = df.reset_index(drop=True)

    y_level = df['rv_1h_fwd'].values
    y_log   = df['log_rv_1h_fwd'].values

    ridge_est = build_estimator(use_ridge=True)
    ols_est   = build_estimator(use_ridge=False)

    models = {
        'har_ols'        : (HAR_COLS,          ols_est,   False),
        'lhar_ols'       : (LHAR_COLS,         ols_est,   False),
        'har_ridge'      : (HAR_COLS,          ridge_est, False),
        'lhar_ridge'     : (LHAR_COLS,         ridge_est, False),
        'full_ridge'     : (FULL_COLS,         ridge_est, False),
        'har_log_ols'    : (HAR_LOG_COLS,      ols_est,   True),
        'har_log_ridge'  : (HAR_LOG_COLS,      ridge_est, True),
        'lhar_log_ols'   : (LHAR_LOG_PLUS_COLS, ols_est,  True),
        'lhar_log_ridge' : (LHAR_LOG_PLUS_COLS, ridge_est, True),
    }

    results = {
        'open_time'  : df['open_time'],
        'y_true'     : y_level,
        'y_rw'       : df['rv_1h'].values,   # naive: current RV as forecast
    }
    alphas_log = {}
    importance_log = {}   # model name -> Series of mean |standardized coef|

    n_folds = (len(df) - TRAIN_WINDOW + STEP - 1) // STEP
    print(f"\nRolling window: train={TRAIN_WINDOW:,} bars, step={STEP:,} bars, "
          f"~{n_folds} re-fits per model")

    for name, (cols, est, log_y) in models.items():
        y = y_log if log_y else y_level
        X = df[cols].values
        t0 = time.time()
        print(f"  Fitting {name:<20} ... ", end='', flush=True)
        preds, fitted = rolling_predict_with_meta(X, y, est, log_target=log_y)
        elapsed = time.time() - t0
        n_valid = (~np.isnan(preds)).sum()
        print(f"done  ({elapsed:.1f}s, {n_valid:,} predictions)")

        results[f'y_{name}'] = preds

        # collect best alphas for Ridge models
        if 'ridge' in name:
            try:
                alphas = [f.named_steps['reg'].alpha_ for f in fitted]
                alphas_log[name] = alphas
            except AttributeError:
                pass

        # feature importance: mean |standardized coefficient| across folds.
        # Coefficients are already on standardized features (post-StandardScaler),
        # so they're directly comparable across features within a model.
        if name in ('full_ridge', 'lhar_log_ridge'):
            importance_log[name] = feature_importance(fitted, cols)

    # ── assemble output ────────────────────────────────────────────────
    out_df = pd.DataFrame(results)

    # trim to prediction window only
    pred_cols = [c for c in out_df.columns if c.startswith('y_')]
    mask = out_df[pred_cols].notna().all(axis=1)
    out_df = out_df[mask].reset_index(drop=True)
    print(f"\n{len(out_df):,} rows with complete predictions")

    out_dir = Path('predictions')
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f'{symbol}_predictions.parquet'
    out_df.to_parquet(out_path, index=False)
    print(f"Saved -> {out_path}")

    # ── summary ───────────────────────────────────────────────────────
    print("\nOut-of-sample RMSE (level, annualised-vol scale × sqrt(252*24)):")
    scale = np.sqrt(252 * 24)
    y_true = out_df['y_true'].values
    for col in [c for c in out_df.columns if c.startswith('y_') and c != 'y_true']:
        y_pred = out_df[col].values
        rmse   = np.sqrt(np.mean((y_true - y_pred) ** 2)) * scale
        corr   = np.corrcoef(y_true, y_pred)[0, 1]
        print(f"  {col:<25}  RMSE={rmse:.4f}  corr={corr:.4f}")

    print("\nMedian selected alpha (Ridge models):")
    for name, alphas in alphas_log.items():
        arr = np.array(alphas)
        print(f"  {name:<22}  median={np.median(arr):.3g}  "
              f"min={arr.min():.3g}  max={arr.max():.3g}")

    # ── feature importance ───────────────────────────────────────────────
    out_results_dir = Path('results') / symbol
    out_results_dir.mkdir(parents=True, exist_ok=True)
    for name, imp in importance_log.items():
        print(f"\nFeature importance — {name} (mean |standardized coef| across folds):")
        print(imp.round(4).to_string())
        imp.round(6).rename('mean_abs_coef').to_csv(
            out_results_dir / f'feature_importance_{name}.csv'
        )


if __name__ == '__main__':
    main()
