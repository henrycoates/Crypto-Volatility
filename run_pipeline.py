"""
Run the full volatility-forecasting pipeline for one or more symbols.

Scripts live in vol_model/; outputs go to features/, predictions/, results/
(all relative to the project root where this file lives).

Steps (skipped if output already exists):
  1. vol_model/feature_engineering.py  → features/{SYM}_features.parquet
  2. vol_model/har_features.py         → features/{SYM}_har_features.parquet
  3. vol_model/ridge_regression.py     → predictions/{SYM}_predictions.parquet
  4. vol_model/garch_benchmark.py      → predictions/{SYM}_garch_predictions.parquet
  5. vol_model/evaluate.py             → results/{SYM}/loss_metrics.csv

Usage
-----
  python run_pipeline.py                          # all 21 symbols
  python run_pipeline.py --symbols BTCUSDT ETHUSDT
  python run_pipeline.py --force-evaluate         # re-run evaluate even if done
"""

import argparse
import subprocess
import sys
from pathlib import Path

SYMBOLS = [
    'ADAUSDT', 'APTUSDT', 'ARBUSDT', 'ATOMUSDT', 'AVAXUSDT',
    'BCHUSDT', 'BNBUSDT', 'BTCUSDT', 'DOGEUSDT', 'DOTUSDT',
    'ETHUSDT', 'INJUSDT', 'LINKUSDT', 'LTCUSDT', 'MATICUSDT',
    'NEARUSDT', 'OPUSDT', 'SOLUSDT', 'TRXUSDT', 'UNIUSDT',
    'XRPUSDT',
]

STEPS = [
    ('vol_model/feature_engineering.py', lambda s: Path('features') / f'{s}_features.parquet'),
    ('vol_model/har_features.py',        lambda s: Path('features') / f'{s}_har_features.parquet'),
    ('vol_model/ridge_regression.py',    lambda s: Path('predictions') / f'{s}_predictions.parquet'),
    ('vol_model/garch_benchmark.py',     lambda s: Path('predictions') / f'{s}_garch_predictions.parquet'),
    ('vol_model/evaluate.py',            lambda s: Path('results') / s / 'loss_metrics.csv'),
]


def run_step(script: str, symbol: str) -> bool:
    cmd = [sys.executable, script, '--symbol', symbol]
    print(f'\n>>> {" ".join(cmd)}')
    result = subprocess.run(cmd)
    return result.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbols', nargs='+', default=SYMBOLS)
    ap.add_argument('--force-evaluate', action='store_true',
                    help='Re-run evaluate.py even if loss_metrics.csv already exists')
    args = ap.parse_args()

    symbols = [s.upper() for s in args.symbols]
    failed = []

    for sym in symbols:
        print(f'\n{"="*60}')
        print(f'  {sym}')
        print(f'{"="*60}')

        for i, (script, output_fn) in enumerate(STEPS):
            out = output_fn(sym)
            is_eval = script == 'vol_model/evaluate.py'

            if out.exists() and not (is_eval and args.force_evaluate):
                print(f'  [skip] {script} — {out} exists')
                continue

            ok = run_step(script, sym)
            if not ok:
                print(f'\n!!! {script} failed for {sym} — skipping remaining steps')
                failed.append((sym, script))
                break

    print(f'\n{"="*60}')
    if failed:
        print('FAILED steps:')
        for sym, script in failed:
            print(f'  {sym}: {script}')
    else:
        print('All symbols complete.')


if __name__ == '__main__':
    main()
