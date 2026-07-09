"""
Portfolio backtest using volatility forecasts from the main pipeline.

Strategy Overview (informed by vol_model evaluation — Step 5)
-------------------------------------------------------------
Volatility-targeting (1/sigma weighting): at the close of day d, allocate
to each asset proportional to 1 / vol_forecast[d].  Returns are earned on
day d+1, which is independent of the features used to form forecasts on d
(no lookahead).

Model selection: driven by the vol_model evaluation results in
results/comparison_RMSE.csv and results/comparison_QLIKE.csv.

  primary model  -- lowest mean RMSE across all coins (Ridge family generally
                     wins on RMSE; full_ridge uses HAR+LHAR+EWMA+price-extreme
                     features with rolling-window Ridge CV)
  secondary model -- lowest mean QLIKE across all coins (lhar_log_ridge trains
                     on log-semivariances — the leverage effect is captured
                     directly via rs_neg/rs_pos rather than a GARCH asymmetry
                     term — and is Jensen-corrected on the log->level
                     back-transform; GARCH(1,1) is the fallback)
  smoothed variant -- EWM smoothing of primary signal to reduce turnover

No-lookahead rule
-----------------
  vol_forecast[date d] = last 5-min bar forecast of day d
                         (computed by compute_vol_forecasts.py)
  Weights are formed at the close of day d using vol_forecast[d].
  Returns are earned on day d+1, which is independent of day d features.

Transaction costs: TC_RATE bps round-trip applied to realised daily turnover.
"""

import numpy as np
import pandas as pd
import polars as pl
from pathlib import Path

TC_RATE      = 10 / 10_000   # 10 bps round trip
EWM_SPAN     = 5             # days for signal smoothing (reduces turnover noise)
REBAL_BUFFER = 0.005         # 50 bps: skip rebalance if weight change is smaller

COL_NAMES = [
    'open_time', 'open', 'high', 'low', 'close', 'volume',
    'close_time', 'quote_volume', 'trades',
    'taker_buy_base', 'taker_buy_quote', 'ignore',
]

# models exported by compute_vol_forecasts.py and available for sizing
AVAILABLE_MODELS = {'full_ridge', 'har_ols', 'har_log_ols', 'lhar_ridge',
                    'lhar_log_ridge', 'garch'}


# ── model selection from Step-5 evaluation ───────────────────────────────────

def select_best_models() -> tuple[str, str]:
    """
    Read vol model comparison tables and return (best_rmse_model, best_qlike_model).
    Falls back to defaults if results not yet generated.
    """
    defaults = ('full_ridge', 'garch')

    rmse_path  = Path('results') / 'comparison_RMSE.csv'
    qlike_path = Path('results') / 'comparison_QLIKE.csv'

    if not rmse_path.exists() or not qlike_path.exists():
        print('  [model selection] comparison tables not found — using defaults '
              f'({defaults[0]}, {defaults[1]})')
        return defaults

    rmse_tbl  = pd.read_csv(rmse_path,  index_col='symbol')
    qlike_tbl = pd.read_csv(qlike_path, index_col='symbol')

    # drop models with NaN for any symbol (incomplete evaluation)
    rmse_clean  = rmse_tbl.dropna(axis=1)
    qlike_clean = qlike_tbl.dropna(axis=1)

    # best = lowest mean loss across all symbols
    best_rmse  = rmse_clean.mean().idxmin()  if not rmse_clean.empty  else defaults[0]
    best_qlike = qlike_clean.mean().idxmin() if not qlike_clean.empty else defaults[1]

    # only use models exported by compute_vol_forecasts.py
    if best_rmse  not in AVAILABLE_MODELS: best_rmse  = defaults[0]
    if best_qlike not in AVAILABLE_MODELS: best_qlike = defaults[1]

    return best_rmse, best_qlike


# ── data loading ──────────────────────────────────────────────────────────────

def load_vol_forecasts() -> pd.DataFrame:
    """Long-format daily vol forecasts produced by compute_vol_forecasts.py."""
    path = Path('data') / 'vol_forecasts.parquet'
    if not path.exists():
        raise FileNotFoundError(
            'data/vol_forecasts.parquet not found — run compute_vol_forecasts.py first.'
        )
    df = pd.read_parquet(path)
    df['date'] = pd.to_datetime(df['date'])
    return df


def load_daily_returns(symbols: list[str]) -> pd.DataFrame:
    """Close-to-close daily log returns for each symbol."""
    closes = {}
    for sym in symbols:
        files = sorted((Path('universe_5m') / sym).glob('*.parquet'))
        if not files:
            continue
        frames = []
        for f in files:
            df = pl.read_parquet(f)
            df.columns = COL_NAMES
            frames.append(
                df.select(['open_time', 'close'])
                  .with_columns(pl.col('open_time').cast(pl.Float64),
                                pl.col('close').cast(pl.Float64))
            )
        raw = pl.concat(frames).sort('open_time').to_pandas()
        raw['open_time'] = pd.to_datetime(raw['open_time'], unit='ms', utc=True)
        raw = raw.drop_duplicates('open_time').set_index('open_time').sort_index()

        daily = raw['close'].resample('D').last().dropna()
        daily.index = daily.index.tz_convert(None)
        closes[sym] = daily

    close_df = pd.DataFrame(closes)
    return np.log(close_df / close_df.shift(1))


# ── portfolio helpers ─────────────────────────────────────────────────────────

def equal_weights(valid: np.ndarray) -> np.ndarray:
    n = valid.sum()
    return np.where(valid, 1.0 / n, 0.0) if n > 0 else np.zeros(len(valid))


def vol_target_weights(rv: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Weights proportional to 1/rv for valid assets, normalised to sum=1."""
    w = np.zeros(len(rv))
    w[valid] = 1.0 / np.maximum(rv[valid], 1e-12)
    total = w.sum()
    return w / total if total > 0 else equal_weights(valid)


def apply_buffer(w_target: np.ndarray, w_current: np.ndarray,
                 valid: np.ndarray, buffer: float) -> np.ndarray:
    """Only rebalance assets where the weight shift exceeds `buffer`."""
    must_trade = (~valid) | (np.abs(w_target - w_current) > buffer)
    w_actual   = np.where(must_trade, w_target, w_current)
    total      = w_actual.sum()
    return w_actual / total if total > 0 else w_target.copy()


def drift_weights(w: np.ndarray, log_ret: np.ndarray) -> np.ndarray:
    """Update held weights after assets drift by log_ret (before next rebalance)."""
    drifted = w * np.exp(log_ret)
    total   = drifted.sum()
    return drifted / total if total > 0 else w.copy()


# ── backtest loop ─────────────────────────────────────────────────────────────

def run_backtest() -> pd.DataFrame:
    primary_model, secondary_model = select_best_models()
    print(f'Vol model selection (from Step-5 evaluation):')
    print(f'  primary   (best RMSE)  -> {primary_model}')
    print(f'  secondary (best QLIKE) -> {secondary_model}')

    forecasts = load_vol_forecasts()

    available = [c for c in [primary_model, secondary_model]
                 if c in forecasts.columns]
    wide = {c: forecasts.pivot(index='date', columns='symbol', values=c)
            for c in available}

    symbols = sorted(set.intersection(*[set(w.columns) for w in wide.values()]))
    N = len(symbols)
    for c in wide:
        wide[c] = wide[c][symbols]

    # causal EWM smoothing on primary signal (no lookahead)
    rv_smooth = wide[primary_model].ewm(span=EWM_SPAN, adjust=False).mean()

    start_date = pd.DatetimeIndex(
        set.intersection(*[set(w.dropna(how='any').index) for w in wide.values()])
    ).min()
    print(f'\nBacktest start (all {N} symbols have forecasts): {start_date.date()}')

    print(f'Loading daily returns for {N} symbols ...')
    daily_ret = load_daily_returns(symbols).reindex(columns=symbols)
    ret_index = daily_ret.index.to_numpy(dtype='datetime64[ns]')

    fcast_dates = wide[primary_model].loc[start_date:].index

    strat_keys = ['equal', 'vt_primary', 'vt_secondary', 'vt_smooth']
    prev = {k: np.zeros(N) for k in strat_keys}

    results = []
    for date in fcast_dates:
        rv_prim = wide[primary_model].loc[date].values
        rv_sec  = wide[secondary_model].loc[date].values if secondary_model in wide else rv_prim
        rv_smt  = rv_smooth.loc[date].values

        vld_p = np.isfinite(rv_prim) & (rv_prim > 0)
        vld_s = np.isfinite(rv_sec)  & (rv_sec  > 0)
        vld_m = np.isfinite(rv_smt)  & (rv_smt  > 0)

        w_eq  = equal_weights(vld_p)
        w_vtp = vol_target_weights(rv_prim, vld_p)
        w_vts = vol_target_weights(rv_sec,  vld_s)
        w_smt = apply_buffer(
            vol_target_weights(rv_smt, vld_m), prev['vt_smooth'], vld_m, REBAL_BUFFER
        )

        tc_eq  = TC_RATE * np.abs(w_eq  - prev['equal']     ).sum()
        tc_vtp = TC_RATE * np.abs(w_vtp - prev['vt_primary'] ).sum()
        tc_vts = TC_RATE * np.abs(w_vts - prev['vt_secondary']).sum()
        tc_smt = TC_RATE * np.abs(w_smt - prev['vt_smooth']  ).sum()

        # earn returns on the NEXT calendar day (no lookahead)
        d_ns = np.datetime64(date, 'ns')
        idx  = np.searchsorted(ret_index, d_ns, side='right')
        if idx >= len(ret_index):
            break
        ret = daily_ret.iloc[idx].fillna(0.0).values

        results.append({
            'date'                          : daily_ret.index[idx],
            'equal_weight'                  : float(w_eq  @ ret) - tc_eq,
            f'vt_{primary_model}'           : float(w_vtp @ ret) - tc_vtp,
            f'vt_{secondary_model}'         : float(w_vts @ ret) - tc_vts,
            f'vt_{primary_model}_smooth'    : float(w_smt @ ret) - tc_smt,
        })

        prev['equal']       = drift_weights(w_eq,  ret)
        prev['vt_primary']  = drift_weights(w_vtp, ret)
        prev['vt_secondary']= drift_weights(w_vts, ret)
        prev['vt_smooth']   = drift_weights(w_smt, ret)

    return pd.DataFrame(results)


# ── reporting ─────────────────────────────────────────────────────────────────

def print_stats(df: pd.DataFrame) -> None:
    cols = [c for c in df.columns if c != 'date']
    print(f'\n{"Strategy":<35}  {"Ann.Ret":>8}  {"Ann.Vol":>8}  '
          f'{"Sharpe":>7}  {"MaxDD":>8}')
    print('-' * 72)
    for col in cols:
        s       = df[col]
        ann_ret = s.mean() * 252
        ann_vol = s.std()  * np.sqrt(252)
        sharpe  = ann_ret / ann_vol if ann_vol > 0 else np.nan
        cum     = s.cumsum()
        max_dd  = (cum - cum.cummax()).min()
        print(f'  {col:<33}  {ann_ret:>+8.2%}  {ann_vol:>8.2%}  '
              f'{sharpe:>7.2f}  {max_dd:>8.2%}')


def main():
    results = run_backtest()

    out = Path('data') / 'backtest_results.parquet'
    Path('data').mkdir(exist_ok=True)
    results.to_parquet(out, index=False)
    print(f'\nSaved {len(results):,} rows -> {out}')
    print(f'Date range: {results["date"].min().date()} - {results["date"].max().date()}')
    print_stats(results)


if __name__ == '__main__':
    main()
