"""
subperiod_analysis.py
=====================
Analyse par sous-période — Régimes 2022 (baissier) vs 2023 (haussier).

Lit directement les outputs d'ABL_execution.py :
  - daily_returns.csv
  - portfolio_values.csv

Ne relance PAS le backtest. Aucune dépendance à Score_continu.py.

Sorties (préfixe SUBPERIOD_ pour ne rien écraser) :
  - SUBPERIOD_metrics.csv        : tableau métriques complet (full / 2022 / 2023)
  - SUBPERIOD_metrics_table.png  : tableau formaté pour le mémoire
  - SUBPERIOD_equity_2022.png    : equity curves renormalisées à 100 — 2022
  - SUBPERIOD_equity_2023.png    : equity curves renormalisées à 100 — 2023
  - SUBPERIOD_equity_comparison.png : panneau 3-en-1 (Full / 2022 / 2023)

Usage :
  python subperiod_analysis.py
"""

# --- Repo-relative paths: every path below is resolved from the repository root,
# --- so the script runs identically on any machine. See README.md > Reproducing.
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import warnings

warnings.filterwarnings("ignore")

# =============================================================================
# 0. CONFIGURATION
# =============================================================================

DAILY_RETURNS_CSV    = 'outputs/daily_returns.csv'
PORTFOLIO_VALUES_CSV = 'outputs/portfolio_values.csv'
OUTPUT_DIR           = 'outputs'
RF_RATE              = 0.0204
TRADING_DAYS_YEAR    = 252

STRATEGIES = [
    'BL Twitter Sentiment (Dynamic)',
    'Dynamic Prior (3M Rolling Risk)',
    'Equally Weighted (1/N)',
    'Euro Stoxx 50 (Benchmark)',
]

COLORS = {
    'BL Twitter Sentiment (Dynamic)':  '#e74c3c',
    'Dynamic Prior (3M Rolling Risk)': '#2980b9',
    'Equally Weighted (1/N)':          '#27ae60',
    'Euro Stoxx 50 (Benchmark)':       '#7f8c8d',
}

LABELS = {
    'BL Twitter Sentiment (Dynamic)':  'BL-Twitter',
    'Dynamic Prior (3M Rolling Risk)': 'Prior Dynamic',
    'Equally Weighted (1/N)':          '1/N',
    'Euro Stoxx 50 (Benchmark)':       'Euro Stoxx 50',
}

# =============================================================================
# 1. CHARGEMENT
# =============================================================================

print("=" * 60)
print("SUB-PERIOD ANALYSIS — 2022 vs 2023")
print("=" * 60)

returns_df   = pd.read_csv(DAILY_RETURNS_CSV,    parse_dates=['trading_date'], index_col='trading_date')
portfolio_df = pd.read_csv(PORTFOLIO_VALUES_CSV, parse_dates=['trading_date'], index_col='trading_date')

ret_2022 = returns_df[returns_df.index.year == 2022]
ret_2023 = returns_df[returns_df.index.year == 2023]
ret_full = returns_df

pf_2022 = portfolio_df[portfolio_df.index.year == 2022]
pf_2023 = portfolio_df[portfolio_df.index.year == 2023]
pf_full = portfolio_df

print(f"  Full period : {returns_df.index.min().date()} → {returns_df.index.max().date()} "
      f"({len(ret_full)} days)")
print(f"  2022        : {ret_2022.index.min().date()} → {ret_2022.index.max().date()} "
      f"({len(ret_2022)} days)")
print(f"  2023        : {ret_2023.index.min().date()} → {ret_2023.index.max().date()} "
      f"({len(ret_2023)} days)\n")

# =============================================================================
# 2. CALCUL DES MÉTRIQUES PAR PÉRIODE
# =============================================================================

def compute_metrics(returns: pd.Series, label: str) -> dict:
    n = len(returns)
    if n < 5:
        return {}
    ann_return  = (1 + returns).prod() ** (TRADING_DAYS_YEAR / n) - 1
    ann_vol     = returns.std() * np.sqrt(TRADING_DAYS_YEAR)
    sharpe      = (ann_return - RF_RATE) / ann_vol if ann_vol > 0 else np.nan
    downside    = returns[returns < 0].std() * np.sqrt(TRADING_DAYS_YEAR)
    sortino     = (ann_return - RF_RATE) / downside if downside > 0 else np.nan
    cum         = (1 + returns).cumprod()
    max_dd      = ((cum - cum.cummax()) / cum.cummax()).min()
    total_return = (1 + returns).prod() - 1
    hit_rate    = (returns > 0).mean()
    gains       = returns[returns > 0].sum()
    losses      = abs(returns[returns < 0].sum())
    omega       = gains / losses if losses > 0 else np.nan
    return {
        'Period':        label,
        'Ann. Return':   ann_return,
        'Total Return':  total_return,
        'Ann. Vol':      ann_vol,
        'Sharpe':        sharpe,
        'Sortino':       sortino,
        'Max Drawdown':  max_dd,
        'Omega':         omega,
        'Hit Rate':      hit_rate,
        'N days':        n,
    }

periods = {
    'Full (2022–2023)': ret_full,
    '2022':             ret_2022,
    '2023':             ret_2023,
}

all_metrics = []
for strategy in STRATEGIES:
    for period_label, ret_df in periods.items():
        if strategy not in ret_df.columns:
            continue
        m = compute_metrics(ret_df[strategy], period_label)
        m['Strategy'] = LABELS[strategy]
        all_metrics.append(m)

df_metrics = pd.DataFrame(all_metrics)

csv_path = os.path.join(OUTPUT_DIR, 'SUBPERIOD_metrics.csv')
df_metrics.to_csv(csv_path, index=False)
print(f"  ✅ Metrics saved: {csv_path}")

print("\n── SHARPE RATIO BY SUB-PERIOD ──")
pivot_sharpe = df_metrics.pivot(index='Strategy', columns='Period', values='Sharpe')
pivot_sharpe = pivot_sharpe[['2022', '2023', 'Full (2022–2023)']]
print(pivot_sharpe.round(3).to_string())

print("\n── ANNUALISED RETURN BY SUB-PERIOD ──")
pivot_ret = df_metrics.pivot(index='Strategy', columns='Period', values='Ann. Return')
pivot_ret = pivot_ret[['2022', '2023', 'Full (2022–2023)']]
print((pivot_ret * 100).round(2).map(lambda x: f"{x:.2f}%").to_string())

print("\n── MAX DRAWDOWN BY SUB-PERIOD ──")
pivot_dd = df_metrics.pivot(index='Strategy', columns='Period', values='Max Drawdown')
pivot_dd = pivot_dd[['2022', '2023', 'Full (2022–2023)']]
print((pivot_dd * 100).round(2).map(lambda x: f"{x:.2f}%").to_string())

# =============================================================================
# 3. TABLEAU FORMATÉ POUR LE MÉMOIRE
# =============================================================================

def make_metrics_table():
    rows = []
    for strategy in STRATEGIES:
        strat_label = LABELS[strategy]
        row = [strat_label]
        for period_label in ['2022', '2023', 'Full (2022–2023)']:
            sub = df_metrics[
                (df_metrics['Strategy'] == strat_label) &
                (df_metrics['Period']   == period_label)
            ]
            if sub.empty:
                row += ['–', '–', '–']
                continue
            s = sub.iloc[0]
            row.append(f"{s['Ann. Return']:+.2%}")
            row.append(f"{s['Sharpe']:+.2f}")
            row.append(f"{s['Max Drawdown']:.2%}")
        rows.append(row)

    col_labels = [
        'Strategy',
        '2022\nAnn. Ret.', '2022\nSharpe', '2022\nMax DD',
        '2023\nAnn. Ret.', '2023\nSharpe', '2023\nMax DD',
        'Full\nAnn. Ret.', 'Full\nSharpe', 'Full\nMax DD',
    ]

    fig, ax = plt.subplots(figsize=(16, 3.2))
    ax.axis('off')

    tbl = ax.table(cellText=rows, colLabels=col_labels,
                   cellLoc='center', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.8)

    for j in range(len(col_labels)):
        cell = tbl[0, j]
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontweight='bold')

    period_colors = {
        1: '#fde8e8', 2: '#fde8e8', 3: '#fde8e8',
        4: '#e8f4fd', 5: '#e8f4fd', 6: '#e8f4fd',
        7: '#f0f0f0', 8: '#f0f0f0', 9: '#f0f0f0',
    }

    for i, row_data in enumerate(rows):
        is_bl = row_data[0] == 'BL-Twitter'
        for j in range(len(col_labels)):
            cell = tbl[i + 1, j]
            if j in period_colors:
                cell.set_facecolor(period_colors[j])
            if is_bl:
                cell.set_text_props(fontweight='bold')

    for i in range(len(rows) + 1):
        for j in [3, 6]:
            tbl[i, j].set_edgecolor('#7f8c8d')

    ax.set_title(
        'Sub-period analysis — Performance by market regime\n'
        '2022 (bear market) | 2023 (bull market) | Full period',
        fontsize=11, fontweight='bold', pad=12
    )

    out = os.path.join(OUTPUT_DIR, 'SUBPERIOD_metrics_table.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Table saved: {out}")


make_metrics_table()

# =============================================================================
# 4. EQUITY CURVES PAR SOUS-PÉRIODE
# =============================================================================

def plot_equity_subperiod(pf_sub: pd.DataFrame, year: int):
    fig, ax = plt.subplots(figsize=(11, 5))

    for strategy in STRATEGIES:
        if strategy not in pf_sub.columns:
            continue
        series      = pf_sub[strategy]
        series_norm = series / series.iloc[0] * 100

        ax.plot(series_norm.index, series_norm.values,
                label=LABELS[strategy],
                color=COLORS[strategy],
                linewidth=2.0 if 'BL' in strategy else 1.3,
                linestyle='-'  if 'BL' in strategy else
                          ('--' if 'Benchmark' in strategy else ':'),
                alpha=0.9)

    ax.axhline(100, color='black', linewidth=0.6, linestyle='--', alpha=0.4)
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f'))
    ax.set_title(
        f'Equity curves — {year} (base 100, January 1st {year})',
        fontsize=12, fontweight='bold'
    )
    ax.set_xlabel('')
    ax.set_ylabel('Portfolio value (base 100)')
    ax.legend(loc='upper left', framealpha=0.85, fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines[['top', 'right']].set_visible(False)

    for strategy in STRATEGIES:
        if strategy not in pf_sub.columns:
            continue
        series    = pf_sub[strategy]
        final_val = series.iloc[-1] / series.iloc[0] * 100
        ax.annotate(
            f"{LABELS[strategy]} : {final_val - 100:+.1f}%",
            xy=(series.index[-1], final_val),
            xytext=(8, 0), textcoords='offset points',
            fontsize=7.5, color=COLORS[strategy], va='center'
        )

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, f'SUBPERIOD_equity_{year}.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Equity curve {year} saved: {out}")


plot_equity_subperiod(pf_2022, 2022)
plot_equity_subperiod(pf_2023, 2023)

# =============================================================================
# 5. PANNEAU COMPARATIF 3-EN-1
# =============================================================================

def plot_comparison_panel():
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    panel_data = [
        (pf_full, 'Full period\n(2022–2023)', 'Full'),
        (pf_2022, '2022\n(bear market)',       '2022'),
        (pf_2023, '2023\n(bull market)',        '2023'),
    ]

    for ax, (pf_sub, title, year_label) in zip(axes, panel_data):
        for strategy in STRATEGIES:
            if strategy not in pf_sub.columns:
                continue
            series      = pf_sub[strategy]
            series_norm = series / series.iloc[0] * 100
            ax.plot(series_norm.index, series_norm.values,
                    label=LABELS[strategy],
                    color=COLORS[strategy],
                    linewidth=2.0 if 'BL' in strategy else 1.2,
                    linestyle='-'  if 'BL' in strategy else
                              ('--' if 'Benchmark' in strategy else ':'),
                    alpha=0.9)

        ax.axhline(100, color='black', linewidth=0.5, linestyle='--', alpha=0.4)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f'))
        ax.set_ylabel('Portfolio value (base 100)', fontsize=8)
        ax.grid(True, alpha=0.25, linestyle='--')
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='x', rotation=30, labelsize=7)

    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg,
               loc='lower center', ncol=4,
               fontsize=9, framealpha=0.85,
               bbox_to_anchor=(0.5, -0.05))

    fig.suptitle(
        'Sub-period analysis — Equity curves (base 100)\n'
        'BL-Twitter Sentiment vs strategic benchmarks',
        fontsize=12, fontweight='bold', y=1.02
    )

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'SUBPERIOD_equity_comparison.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Comparison panel saved: {out}")


plot_comparison_panel()

# =============================================================================
# 6. DIAGNOSTIC CONSOLE
# =============================================================================

print("\n" + "=" * 60)
print("DIAGNOSTIC — BL-Twitter vs Benchmark")
print("=" * 60)

bl_label    = LABELS['BL Twitter Sentiment (Dynamic)']
bench_label = LABELS['Euro Stoxx 50 (Benchmark)']

for period_label in ['2022', '2023', 'Full (2022–2023)']:
    bl    = df_metrics[(df_metrics['Strategy'] == bl_label)    & (df_metrics['Period'] == period_label)].iloc[0]
    bench = df_metrics[(df_metrics['Strategy'] == bench_label) & (df_metrics['Period'] == period_label)].iloc[0]
    delta_sharpe = bl['Sharpe'] - bench['Sharpe']
    winner = "BL-Twitter ✅" if delta_sharpe > 0 else "Benchmark ❌"
    print(f"\n  {period_label}")
    print(f"    BL-Twitter : Ret={bl['Ann. Return']:+.2%}  Sharpe={bl['Sharpe']:+.3f}  MaxDD={bl['Max Drawdown']:.2%}")
    print(f"    Benchmark  : Ret={bench['Ann. Return']:+.2%}  Sharpe={bench['Sharpe']:+.3f}  MaxDD={bench['Max Drawdown']:.2%}")
    print(f"    ΔSharpe    : {delta_sharpe:+.3f} → {winner}")

print("\n" + "=" * 60)
print(f"All SUBPERIOD_* files saved in: {os.path.abspath(OUTPUT_DIR)}")
print("=" * 60)