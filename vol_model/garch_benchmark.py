"""
Step 4: GARCH(1,1) benchmark.

Rolling-window scheme matches Step 3:
  Train  : 1 year   (105,120 × 5-min bars)
  Step   : 1 week   (2,016 bars)

At each test bar t the forecast is:
  RV_hat_t = sqrt( sum_{k=1}^{12} h_{t+k|t} )

h_{t+1|t} is computed from the fitted parameters and the running filter state
(h_t, r_t) carried through the test window without refitting.  Multi-step
variance is extrapolated analytically via the GARCH mean-reversion formula.

Output: predictions/BTCUSDT_garch_predictions.parquet
"""

import argparse
import time
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from arch import arch_model

TRAIN_WINDOW = 12 * 24 * 365   # 1 year  = 105,120 bars
STEP         = 12 * 24 * 7     # 1 week  =   2,016 bars
HORIZON      = 12               # 1h ahead = 12 × 5-min bars


# ── GARCH fitting ─────────────────────────────────────────────────────────────

def _fit(returns: np.ndarray):
    """Fit GARCH(1,1) on `returns`. Returns arch Result."""
    am = arch_model(returns * 100, vol='Garch', p=1, o=0, q=1,
                    mean='Zero', dist='normal')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return am.fit(disp='off', show_warning=False)


def _extract(res) -> dict:
    """
    Extract parameters from a fitted result.

    arch works internally on returns×100; omega is already reported in
    (return×100)^2 units.  We pass those same scaled returns into the
    filter, so no additional conversion is needed here.
    """
    p     = res.params
    omega = float(p['omega'])
    alpha = float(p['alpha[1]'])
    beta  = float(p['beta[1]'])
    # h values from res.conditional_volatility are in (return×100) units
    return dict(omega=omega, alpha=alpha, beta=beta)


# ── multi-step variance forecast ──────────────────────────────────────────────

def _rv_forecast(r_t: float, h_t: float, params: dict) -> float:
    """
    Given filter state (r_t, h_t) and fitted params, return
    sqrt( sum_{k=1}^{HORIZON} h_{t+k|t} ).

    r_t and h_t must be in the SAME unit system as params (returns×100 here).
    Returns are converted back to natural-scale RV at the end.
    """
    omega = params['omega']
    alpha = params['alpha']
    beta  = params['beta']

    # one-step conditional variance
    h1 = omega + alpha * r_t ** 2 + beta * h_t
    h1 = max(h1, 1e-20)

    pers = min(alpha + beta, 0.9999)

    sigma2 = omega / max(1.0 - pers, 1e-10)

    # analytic h path: h_{t+k} = sigma2 + pers^{k-1} * (h1 - sigma2)
    h_sum = 0.0
    diff  = h1 - sigma2
    pk    = 1.0
    for _ in range(HORIZON):
        h_sum += sigma2 + pk * diff
        pk    *= pers

    # convert from (return×100)^2 units back to natural-scale RV
    return float(np.sqrt(max(h_sum, 0.0))) / 100.0


# ── rolling prediction ─────────────────────────────────────────────────────────

def rolling_garch(returns: np.ndarray) -> np.ndarray:
    """
    Rolling-window GARCH(1,1) predictions aligned with `returns`.

    Parameters
    ----------
    returns : log returns in natural scale (not ×100)

    Returns
    -------
    preds : array of same length as returns; NaN before the first prediction.
    """
    n     = len(returns)
    preds = np.full(n, np.nan)

    starts     = list(range(0, n - TRAIN_WINDOW, STEP))
    n_folds    = len(starts)
    fold_times = []
    label      = 'GARCH(1,1)'

    for i, start in enumerate(starts):
        end_train = start + TRAIN_WINDOW
        end_pred  = min(end_train + STEP, n)

        t0 = time.time()

        try:
            res    = _fit(returns[start:end_train])
            params = _extract(res)
        except Exception as exc:
            print(f"\n    [{label}] fold {i+1}: fit failed ({exc}) — skipping")
            continue

        # ── initialise filter state at start of test window ──────────────
        # res.conditional_volatility is in (return×100) units
        h_Tm1 = float(res.conditional_volatility[-1]) ** 2
        r_Tm1 = float(returns[end_train - 1]) * 100.0  # scale to ×100

        omega = params['omega']
        alpha = params['alpha']
        beta  = params['beta']

        # h_T  = conditional variance of the FIRST test return
        h_curr = max(omega + alpha * r_Tm1 ** 2 + beta * h_Tm1, 1e-20)

        # ── step through test window ──────────────────────────────────────
        for t in range(end_train, end_pred):
            r_t = returns[t] * 100.0   # scale to match params

            preds[t] = _rv_forecast(r_t, h_curr, params)

            # update filter: h_{t+1} = f(r_t, h_t)
            h_curr = max(omega + alpha * r_t ** 2 + beta * h_curr, 1e-20)

        elapsed = time.time() - t0
        fold_times.append(elapsed)
        eta = np.mean(fold_times) * (n_folds - i - 1)
        n_pred = end_pred - end_train
        print(f"    fold {i+1:3d}/{n_folds}  preds={n_pred}  "
              f"elapsed={elapsed:.1f}s  ETA={eta:.0f}s")

    return preds


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbol', default='BTCUSDT')
    symbol = ap.parse_args().symbol.upper()

    src = Path('features') / f'{symbol}_har_features.parquet'
    print(f"Loading {src} ...")
    df = pd.read_parquet(src)
    print(f"  {len(df):,} rows  |  "
          f"{df['open_time'].min()} -> {df['open_time'].max()}")

    returns = df['log_return'].values
    y_true  = df['rv_1h_fwd'].values

    n_folds = max(1, (len(df) - TRAIN_WINDOW + STEP - 1) // STEP)
    print(f"\nRolling window: train={TRAIN_WINDOW:,}  step={STEP:,}  "
          f"~{n_folds} re-fits per model")

    results = {
        'open_time': df['open_time'].values,
        'y_true':    y_true,
    }

    print("\nFitting GARCH(1,1) ...")
    t0    = time.time()
    preds = rolling_garch(returns)
    elapsed = time.time() - t0
    n_valid = int((~np.isnan(preds)).sum())
    print(f"  GARCH(1,1) done in {elapsed:.0f}s  |  {n_valid:,} predictions")
    results['y_garch'] = preds

    # ── save ──────────────────────────────────────────────────────────────
    out_df = pd.DataFrame(results)
    pred_cols = ['y_garch']
    mask   = out_df[pred_cols].notna().all(axis=1) & out_df['y_true'].notna()
    out_df = out_df[mask].reset_index(drop=True)

    out_dir  = Path('predictions')
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f'{symbol}_garch_predictions.parquet'
    out_df.to_parquet(out_path, index=False)
    print(f"\nSaved -> {out_path}  ({len(out_df):,} rows)")

    # ── GARCH-only metrics ────────────────────────────────────────────────
    scale  = np.sqrt(252 * 24)
    y_t    = out_df['y_true'].values

    print("\nOut-of-sample RMSE (level, annualised-vol scale x sqrt(252x24)):")
    for col in pred_cols:
        yp   = out_df[col].values
        rmse = np.sqrt(np.nanmean((y_t - yp) ** 2)) * scale
        corr = float(np.corrcoef(y_t, yp)[0, 1])
        print(f"  {col:<22}  RMSE={rmse:.4f}  corr={corr:.4f}")

    # ── compare with ridge if available ──────────────────────────────────
    ridge_path = Path('predictions') / f'{symbol}_predictions.parquet'
    if ridge_path.exists():
        print("\nLoading ridge predictions for comparison ...")
        rdf = pd.read_parquet(ridge_path)
        # normalise timezone representation before merging
        def _to_utc_naive(s):
            s = pd.to_datetime(s)
            if s.dt.tz is not None:
                s = s.dt.tz_convert('UTC').dt.tz_localize(None)
            return s
        out_merge = out_df.copy()
        rdf_merge = rdf.copy()
        out_merge['open_time'] = _to_utc_naive(out_merge['open_time'])
        rdf_merge['open_time'] = _to_utc_naive(rdf_merge['open_time'])
        merged = pd.merge(out_merge, rdf_merge, on='open_time', suffixes=('_g', '_r'))
        if len(merged) == 0:
            print("  No overlapping timestamps — skipping comparison")
            return

        y_ref  = merged['y_true_r'].values
        print(f"  Overlapping rows: {len(merged):,}")
        print("\nComparative RMSE:")

        all_pred_cols = (
            pred_cols
            + [c for c in rdf.columns if c.startswith('y_') and c != 'y_true']
        )
        for col in all_pred_cols:
            src_col = col + '_g' if col + '_g' in merged.columns else col
            if src_col not in merged.columns:
                continue
            yp   = merged[src_col].values
            mask2 = ~np.isnan(yp) & ~np.isnan(y_ref)
            if mask2.sum() == 0:
                continue
            rmse = np.sqrt(np.mean((y_ref[mask2] - yp[mask2]) ** 2)) * scale
            corr = float(np.corrcoef(y_ref[mask2], yp[mask2])[0, 1])
            print(f"  {col:<25}  RMSE={rmse:.4f}  corr={corr:.4f}")
    else:
        print("\n(Ridge predictions not found — run ridge_regression.py first "
              "for a comparative table)")


if __name__ == '__main__':
    main()
