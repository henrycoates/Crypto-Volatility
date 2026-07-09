"""
Aggregate loss_metrics.csv from all symbols into a single comparison table.

Outputs
-------
  results/comparison_RMSE.csv   — RMSE for each (symbol × model)
  results/comparison_QLIKE.csv  — QLIKE for each (symbol × model)
  results/comparison_all.csv    — both metrics stacked (symbol, model, RMSE, QLIKE)

Prints a formatted table to stdout.

Usage
-----
  python compare_results.py
"""

import pandas as pd
from pathlib import Path

SYMBOLS = [
    'ADAUSDT', 'APTUSDT', 'ARBUSDT', 'ATOMUSDT', 'AVAXUSDT',
    'BCHUSDT', 'BNBUSDT', 'BTCUSDT', 'DOGEUSDT', 'DOTUSDT',
    'ETHUSDT', 'INJUSDT', 'LINKUSDT', 'LTCUSDT', 'MATICUSDT',
    'NEARUSDT', 'OPUSDT', 'SOLUSDT', 'TRXUSDT', 'UNIUSDT',
    'XRPUSDT',
]

MODEL_ORDER = [
    'rw', 'har_ols', 'lhar_ols',
    'har_ridge', 'lhar_ridge', 'full_ridge',
    'har_log_ols', 'har_log_ridge',
    'lhar_log_ols', 'lhar_log_ridge',
    'garch',
]


def load_all() -> pd.DataFrame:
    rows = []
    missing = []
    for sym in SYMBOLS:
        path = Path('results') / sym / 'loss_metrics.csv'
        if not path.exists():
            missing.append(sym)
            continue
        df = pd.read_csv(path, index_col='model')
        for model in df.index:
            rows.append(dict(
                symbol=sym,
                model=model,
                RMSE=df.loc[model, 'RMSE'],
                QLIKE=df.loc[model, 'QLIKE'],
            ))
    if missing:
        print(f'Missing results for: {", ".join(missing)}')
    return pd.DataFrame(rows)


def pivot_metric(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    piv = df.pivot(index='symbol', columns='model', values=metric)
    # reorder columns to MODEL_ORDER (keep any extras at end)
    ordered = [m for m in MODEL_ORDER if m in piv.columns]
    extra   = [m for m in piv.columns if m not in MODEL_ORDER]
    return piv[ordered + extra]


def main():
    df = load_all()
    if df.empty:
        print('No results found. Run run_pipeline.py first.')
        return

    rmse_tbl  = pivot_metric(df, 'RMSE')
    qlike_tbl = pivot_metric(df, 'QLIKE')

    print('\n-- RMSE (annualised vol scale) ---------------------------------')
    print(rmse_tbl.round(5).to_string())

    print('\n-- QLIKE -------------------------------------------------------')
    print(qlike_tbl.round(5).to_string())

    # highlight best model per symbol for each metric
    print('\n-- Best model per symbol ---------------------------------------')
    best = pd.DataFrame({
        'best_RMSE' : rmse_tbl.idxmin(axis=1),
        'best_QLIKE': qlike_tbl.idxmin(axis=1),
    })
    print(best.to_string())

    out = Path('results')
    out.mkdir(exist_ok=True)
    rmse_tbl.round(6).to_csv(out / 'comparison_RMSE.csv')
    qlike_tbl.round(6).to_csv(out / 'comparison_QLIKE.csv')
    df.round(6).to_csv(out / 'comparison_all.csv', index=False)
    print('\nSaved -> results/comparison_RMSE.csv, comparison_QLIKE.csv, comparison_all.csv')


if __name__ == '__main__':
    main()
