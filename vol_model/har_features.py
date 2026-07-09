"""
Step 2: HAR and LHAR feature sets.

Loads features/BTCUSDT_features.parquet (step 1) and adds:

  HAR components:
    rv_1h, rv_1d, rv_1w  (already present from step 1)

  LHAR components (leverage / asymmetry):
    rs_neg_{1h,1d,1w}  — negative realised semivariance (downside)
    rs_pos_{1h,1d,1w}  — positive realised semivariance (upside)
    Identity: rs_neg^2 + rs_pos^2 == rv^2 (variance decomposition)

  Log-RV columns:
    log_rv_{1h,1d,1w}, log_rv_1h_fwd
    (log transform improves normality; used for log-HAR specification)

Saves: features/BTCUSDT_har_features.parquet
"""

import argparse
import numpy as np
import pandas as pd
import polars as pl
from pathlib import Path
BARS_PER_HOUR = 12

WINDOWS = {
    '1h': BARS_PER_HOUR,
    '1d': 24 * BARS_PER_HOUR,
    '1w': 7 * 24 * BARS_PER_HOUR,
}


def add_semivariances(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling positive / negative realised semivariances."""
    r = df['log_return']
    r2 = r ** 2

    r2_neg = r2.where(r < 0, 0.0)
    r2_pos = r2.where(r >= 0, 0.0)

    for tag, w in WINDOWS.items():
        df[f'rs_neg_{tag}'] = np.sqrt(r2_neg.rolling(w, min_periods=w).sum())
        df[f'rs_pos_{tag}'] = np.sqrt(r2_pos.rolling(w, min_periods=w).sum())

    return df


def add_log_rv(df: pd.DataFrame) -> pd.DataFrame:
    """Log-transform RV columns (using 1w window as the binding constraint)."""
    for tag in ('1h', '1d', '1w'):
        col = f'rv_{tag}'
        df[f'log_{col}'] = np.log(df[col].clip(lower=1e-12))

    df['log_rv_1h_fwd'] = np.log(df['rv_1h_fwd'].clip(lower=1e-12))
    return df


def verify_semivariance_identity(df: pd.DataFrame) -> None:
    """rs_neg^2 + rs_pos^2 should equal rv^2 (up to floating-point)."""
    for tag in WINDOWS:
        lhs = df[f'rs_neg_{tag}'] ** 2 + df[f'rs_pos_{tag}'] ** 2
        rhs = df[f'rv_{tag}'] ** 2
        max_err = (lhs - rhs).abs().max()
        print(f"  semivariance identity check ({tag}): max |err| = {max_err:.2e}")


def har_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the HAR model X matrix (level specification)."""
    return df[['rv_1h', 'rv_1d', 'rv_1w']].copy()


def lhar_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the LHAR model X matrix (Patton & Sheppard 2015, level spec)."""
    return df[[
        'rs_neg_1h', 'rs_pos_1h',
        'rs_neg_1d', 'rs_pos_1d',
        'rs_neg_1w', 'rs_pos_1w',
    ]].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbol', default='BTCUSDT')
    symbol = ap.parse_args().symbol.upper()

    src = Path('features') / f'{symbol}_features.parquet'
    print(f"Loading {src} ...")
    df = pd.read_parquet(src)
    print(f"  {len(df):,} rows, columns: {df.columns.tolist()}")

    print("Computing realised semivariances ...")
    df = add_semivariances(df)

    print("Adding log-RV columns ...")
    df = add_log_rv(df)

    # drop rows where new semivariance columns have NaN (1w warm-up rows
    # that weren't already dropped — should be none after step 1 trim)
    df = df.dropna(subset=['rs_neg_1w', 'rs_pos_1w'])
    print(f"  {len(df):,} rows after trim")

    print("\nSemivariance identity checks:")
    verify_semivariance_identity(df)

    out_path = Path('features') / f'{symbol}_har_features.parquet'
    df.reset_index(drop=True).to_parquet(out_path, index=False)
    print(f"\nSaved -> {out_path}")

    print("\nHAR feature matrix (first 3 rows):")
    print(har_feature_matrix(df).head(3).to_string())

    print("\nLHAR feature matrix (first 3 rows):")
    print(lhar_feature_matrix(df).head(3).to_string())

    print("\nDescriptive statistics — semivariance columns:")
    sv_cols = [c for c in df.columns if c.startswith('rs_')]
    print(df[sv_cols].describe().round(6).to_string())

    print("\nLog-RV column summary:")
    log_cols = [c for c in df.columns if c.startswith('log_rv')]
    print(df[log_cols].describe().round(4).to_string())

    # decomposition: fraction of variance explained by downside moves
    for tag in WINDOWS:
        rv2 = df[f'rv_{tag}'] ** 2
        neg_share = (df[f'rs_neg_{tag}'] ** 2 / rv2.replace(0, np.nan)).mean()
        print(f"  Downside variance share ({tag}): {neg_share:.1%}")


if __name__ == '__main__':
    main()
