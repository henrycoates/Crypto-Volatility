"""
Step 6: Seasonality analysis — volatility by hour-of-day and day-of-week.

Uses rv_1h_fwd (forward 1-h realised volatility) as the measure so the
plots answer "when is *future* volatility high", consistent with the
forecasting framing of the project.

Outputs (saved to plots/)
-------------------------
  seasonality_hourly.png    — mean ± 1 SD annualised vol by UTC hour
  seasonality_daily.png     — mean ± 1 SD annualised vol by day-of-week
  seasonality_heatmap.png   — mean annualised vol, hour × day heatmap
  seasonality_summary.png   — all three panels in one figure
"""

import argparse
import matplotlib
matplotlib.use('Agg')           # non-interactive; saves to files

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

SCALE     = np.sqrt(252 * 24)   # annualise 1-h RV → per-year
DAY_NAMES = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
PALETTE   = 'Blues_d'

sns.set_theme(style='whitegrid', font_scale=1.05)
plt.rcParams['figure.dpi'] = 150


# ── helpers ───────────────────────────────────────────────────────────────────

def _load(symbol: str) -> pd.DataFrame:
    df = pd.read_parquet(Path('features') / f'{symbol}_har_features.parquet')
    df['open_time'] = pd.to_datetime(df['open_time'], utc=True)
    df['hour'] = df['open_time'].dt.hour
    df['dow']  = df['open_time'].dt.dayofweek   # 0 = Monday
    df['vol']  = df['rv_1h_fwd'] * SCALE        # annualised vol, forward
    df['vol_bwd'] = df['rv_1h'] * SCALE         # annualised vol, backward
    return df.dropna(subset=['vol'])


def _agg(series: pd.Series, by: pd.Series) -> pd.DataFrame:
    g = series.groupby(by)
    return pd.DataFrame({
        'mean'  : g.mean(),
        'median': g.median(),
        'sd'    : g.std(),
        'q10'   : g.quantile(0.10),
        'q90'   : g.quantile(0.90),
        'n'     : g.count(),
    })


# ── plot functions ────────────────────────────────────────────────────────────

def plot_hourly(df: pd.DataFrame, ax: plt.Axes) -> pd.DataFrame:
    stats = _agg(df['vol'], df['hour'])

    hours = stats.index.values
    ax.fill_between(hours,
                    stats['mean'] - stats['sd'],
                    stats['mean'] + stats['sd'],
                    alpha=0.18, color='steelblue', label='±1 SD')
    ax.fill_between(hours, stats['q10'], stats['q90'],
                    alpha=0.10, color='navy', label='10–90 pct')
    ax.plot(hours, stats['mean'],   color='steelblue', lw=2,   label='Mean')
    ax.plot(hours, stats['median'], color='navy',      lw=1.4,
            linestyle='--', label='Median')

    ax.set_xlabel('Hour of day (UTC)')
    ax.set_ylabel('Annualised RV')
    ax.set_title('Volatility by Hour of Day (UTC)', fontweight='bold')
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:.2f}'))
    return stats


def plot_daily(df: pd.DataFrame, ax: plt.Axes) -> pd.DataFrame:
    stats = _agg(df['vol'], df['dow'])

    x    = np.arange(7)
    bars = ax.bar(x, stats['mean'], color=sns.color_palette('Blues_d', 7),
                  width=0.6, zorder=3)
    ax.errorbar(x, stats['mean'], yerr=stats['sd'],
                fmt='none', color='#333', capsize=4, lw=1.5, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(DAY_NAMES)
    ax.set_xlabel('Day of week')
    ax.set_ylabel('Annualised RV')
    ax.set_title('Volatility by Day of Week', fontweight='bold')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:.2f}'))
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8)
    return stats


def plot_heatmap(df: pd.DataFrame, ax: plt.Axes) -> pd.DataFrame:
    pivot = (
        df.groupby(['hour', 'dow'])['vol']
        .mean()
        .unstack(level='dow')
    )
    pivot.columns = [DAY_NAMES[c] for c in pivot.columns]

    sns.heatmap(
        pivot,
        ax=ax,
        cmap='YlOrRd',
        annot=False,
        linewidths=0.3,
        linecolor='white',
        cbar_kws={'label': 'Annualised RV', 'shrink': 0.85},
    )
    ax.set_xlabel('Day of week')
    ax.set_ylabel('Hour of day (UTC)')
    ax.set_title('Volatility Heatmap: Hour × Day', fontweight='bold')
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)
    return pivot


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbol', default='BTCUSDT')
    symbol = ap.parse_args().symbol.upper()

    print(f'Loading features/{symbol}_har_features.parquet ...')
    df = _load(symbol)
    n_days = (df['open_time'].max() - df['open_time'].min()).days
    print(f'  {len(df):,} rows  |  {n_days} days  '
          f'({df["open_time"].min().date()} -> {df["open_time"].max().date()})')

    out = Path('plots') / symbol
    out.mkdir(parents=True, exist_ok=True)

    # ── individual plots ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    h_stats = plot_hourly(df, ax)
    fig.tight_layout()
    fig.savefig(out / 'seasonality_hourly.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    d_stats = plot_daily(df, ax)
    fig.tight_layout()
    fig.savefig(out / 'seasonality_daily.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    pivot = plot_heatmap(df, ax)
    fig.tight_layout()
    fig.savefig(out / 'seasonality_heatmap.png')
    plt.close(fig)

    # ── summary 3-panel figure ───────────────────────────────────────────
    fig = plt.figure(figsize=(16, 10))
    gs  = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.30)

    ax_h  = fig.add_subplot(gs[0, :])   # top: full-width hourly
    ax_d  = fig.add_subplot(gs[1, 0])   # bottom-left: daily
    ax_hm = fig.add_subplot(gs[1, 1])   # bottom-right: heatmap

    plot_hourly(df, ax_h)
    plot_daily(df, ax_d)
    plot_heatmap(df, ax_hm)

    date_range = f'{df["open_time"].min().year}-{df["open_time"].max().year}'
    fig.suptitle(f'{symbol} Realised Volatility Seasonality  ({date_range})',
                 fontsize=14, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(out / 'seasonality_summary.png', bbox_inches='tight')
    plt.close(fig)

    # ── printed summary ──────────────────────────────────────────────────
    print('\n── Hourly seasonality (annualised RV, forward 1h) ───────────────')
    print(h_stats[['mean', 'median', 'sd', 'n']].round(4).to_string())

    peak_h   = int(h_stats['mean'].idxmax())
    trough_h = int(h_stats['mean'].idxmin())
    amp_h    = h_stats['mean'].max() / h_stats['mean'].min()
    print(f'\n  Peak hour  : {peak_h:02d}:00 UTC  '
          f'(mean vol = {h_stats.loc[peak_h, "mean"]:.4f})')
    print(f'  Trough hour: {trough_h:02d}:00 UTC  '
          f'(mean vol = {h_stats.loc[trough_h, "mean"]:.4f})')
    print(f'  Peak / trough ratio: {amp_h:.2f}x')

    print('\n── Daily seasonality (annualised RV, forward 1h) ────────────────')
    d_stats.index = [DAY_NAMES[i] for i in d_stats.index]
    print(d_stats[['mean', 'median', 'sd', 'n']].round(4).to_string())

    peak_d   = d_stats['mean'].idxmax()
    trough_d = d_stats['mean'].idxmin()
    amp_d    = d_stats['mean'].max() / d_stats['mean'].min()
    print(f'\n  Peak day  : {peak_d}  '
          f'(mean vol = {d_stats.loc[peak_d, "mean"]:.4f})')
    print(f'  Trough day: {trough_d}  '
          f'(mean vol = {d_stats.loc[trough_d, "mean"]:.4f})')
    print(f'  Peak / trough ratio: {amp_d:.2f}x')

    print(f'\nSaved -> plots/{symbol}/seasonality_{{hourly,daily,heatmap,summary}}.png')


if __name__ == '__main__':
    main()
