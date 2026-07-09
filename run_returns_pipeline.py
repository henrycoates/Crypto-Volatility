"""
Run the returns-model pipeline.

Prerequisite: run_pipeline.py must have completed first (vol model predictions
and evaluation results must exist in predictions/ and results/).

Steps
-----
  1. returns_model/build_returns.py      → data/returns_5m.parquet
  2. returns_model/compute_vol_forecasts.py → data/vol_forecasts.parquet
  3. returns_model/backtest.py           → data/backtest_results.parquet

Usage
-----
  python run_returns_pipeline.py
  python run_returns_pipeline.py --force   # re-run all steps
"""

import argparse
import subprocess
import sys
from pathlib import Path

STEPS = [
    ('returns_model/build_returns.py',       Path('data') / 'returns_5m.parquet'),
    ('returns_model/compute_vol_forecasts.py', Path('data') / 'vol_forecasts.parquet'),
    ('returns_model/backtest.py',            Path('data') / 'backtest_results.parquet'),
]


def run_step(script: str) -> bool:
    cmd = [sys.executable, script]
    print(f'\n>>> {" ".join(cmd)}')
    return subprocess.run(cmd).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true', help='Re-run all steps')
    args = ap.parse_args()

    for script, output in STEPS:
        if output.exists() and not args.force:
            print(f'[skip] {script} — {output} exists')
            continue
        if not run_step(script):
            print(f'\n!!! {script} failed — aborting')
            sys.exit(1)

    print('\nReturns pipeline complete.')


if __name__ == '__main__':
    main()
