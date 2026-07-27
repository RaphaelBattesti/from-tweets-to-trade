"""
tests_econometriques.py  — v4 (English plots, threshold=1.5)
=============================================================
Standalone econometric test script.
Loads data exported by BL_Comparaison.py.

Portfolio tests:
    [P1] Jobson-Korkie / Memmel  — Sharpe ratio + bootstrap CI
    [P2] Jensen alpha HAC        — Security Market Line
    [P3] Rolling Sharpe          — Temporal stability + drawdown
    [P4] Kolmogorov-Smirnov      — KDE + CDF comparison
    [P5] Mann-Whitney            — Violin + boxplots of returns

Sentiment signal tests:
    [S1] ADF                     — Signal over time by asset
    [S2] Jarque-Bera             — Histograms + QQ-plots
    [S3] Granger                 — p-value heatmap by asset/lag
    [S4] Predictive regression   — Scatter signal vs return J+1
    [S5] Lagged correlations     — Barplot of rho by horizon

Tail signal tests (|z| > threshold):
    [S6] Conditional regression + Chow — beta tails vs normal
    [S7] Event study             — Returns J+1/J+5 by regime
    [S8] Binomial test           — Directional accuracy in tails
    [S9] Tail asymmetry          — Positive vs negative tails
    [S10] Pooled binomial test   — All assets combined
"""

# --- Repo-relative paths: every path below is resolved from the repository root,
# --- so the script runs identically on any machine. See README.md > Reproducing.
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from scipy.stats import ks_2samp, mannwhitneyu, jarque_bera, skew, kurtosis
from statsmodels.tsa.stattools import adfuller, grangercausalitytests

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams.update({'figure.dpi': 150, 'savefig.dpi': 300,
                     'font.size': 11, 'axes.titlesize': 13,
                     'axes.titleweight': 'bold'})

# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_PATH    = '.'
OUTPUTS_PATH = f'{BASE_PATH}/outputs'
RF_RATE      = 0.0204
TRADING_DAYS = 252
ASSETS       = ['Adidas', 'BASF', 'Daimler', 'CRH', 'Philips']

PORTFOLIO_NAMES = {
    'BL Twitter Sentiment (Dynamic)':  'BL Twitter',
    'Dynamic Prior (3M Rolling Risk)': 'Prior Dyn.',
    'Equally Weighted (1/N)':          '1/N',
    'Euro Stoxx 50 (Benchmark)':       'Benchmark',
}

COLORS = {
    'Euro Stoxx 50 (Benchmark)':       '#7f8c8d',
    'Dynamic Prior (3M Rolling Risk)': '#4575b4',
    'Equally Weighted (1/N)':          '#27ae60',
    'BL Twitter Sentiment (Dynamic)':  '#d73027',
}
ASSET_COLORS = sns.color_palette("Set2", n_colors=len(ASSETS))

# =============================================================================
# DATA LOADING
# =============================================================================
print("=" * 65)
print("LOADING DATA")
print("=" * 65)

portfolio_value   = pd.read_csv(f'{OUTPUTS_PATH}/portfolio_values.csv',
                                 index_col=0, parse_dates=True)
daily_returns_all = pd.read_csv(f'{OUTPUTS_PATH}/daily_returns.csv',
                                 index_col=0, parse_dates=True)
panel_data        = pd.read_csv(f'{OUTPUTS_PATH}/panel_data.csv',
                                 parse_dates=['trading_date'])
df_metrics        = pd.read_csv(f'{OUTPUTS_PATH}/performance_metrics.csv',
                                 index_col=0)

print(f"  Period       : {daily_returns_all.index[0].date()} → "
      f"{daily_returns_all.index[-1].date()}")
print(f"  Observations : {len(daily_returns_all)} trading days")

rf_daily           = RF_RATE / TRADING_DAYS
excess_returns     = daily_returns_all.subtract(rf_daily)
bench_col          = 'Euro Stoxx 50 (Benchmark)'
bl_col             = 'BL Twitter Sentiment (Dynamic)'
prior_col          = 'Dynamic Prior (3M Rolling Risk)'
ew_col             = 'Equally Weighted (1/N)'
portfolios_to_test = [bl_col, prior_col, ew_col]

os.makedirs(f'{OUTPUTS_PATH}/tests', exist_ok=True)
results_summary = {}


# =============================================================================
# [P1] JOBSON-KORKIE / MEMMEL — Sharpe ratio differences + bootstrap CI
# =============================================================================
print("\n" + "=" * 65)
print("[P1] JOBSON-KORKIE / MEMMEL — Sharpe ratio")
print("=" * 65)

def jobson_korkie_test(r1, r2, rf=rf_daily):
    e1, e2 = r1 - rf, r2 - rf
    n = len(r1)
    mu1, mu2 = e1.mean(), e2.mean()
    s1,  s2  = e1.std(),  e2.std()
    s12 = np.cov(e1, e2)[0, 1]
    sr1 = mu1 / s1 * np.sqrt(TRADING_DAYS)
    sr2 = mu2 / s2 * np.sqrt(TRADING_DAYS)
    theta = (1/n) * (2*s1**2*s2**2 - 2*s1*s2*s12
                     + 0.5*mu1**2*s2**2 + 0.5*mu2**2*s1**2
                     - mu1*mu2*s12)
    z = (sr1 - sr2) / np.sqrt(theta * TRADING_DAYS)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return sr1, sr2, z, p

def bootstrap_sharpe_ci(returns, rf=rf_daily, n_boot=2000, ci=0.95):
    """Bootstrap confidence interval on the Sharpe ratio."""
    excess = returns - rf
    sr_boot = []
    for _ in range(n_boot):
        sample = np.random.choice(excess, size=len(excess), replace=True)
        sr_boot.append(sample.mean() / sample.std() * np.sqrt(TRADING_DAYS))
    alpha = (1 - ci) / 2
    return np.percentile(sr_boot, [alpha*100, (1-alpha)*100])

jk_results = []
sharpe_vals, ci_lows, ci_highs, colors_bar = [], [], [], []

all_cols = portfolios_to_test + [bench_col]
for col in all_cols:
    r = daily_returns_all[col].dropna()
    sr = (r - rf_daily).mean() / (r - rf_daily).std() * np.sqrt(TRADING_DAYS)
    ci = bootstrap_sharpe_ci(r)
    sharpe_vals.append(sr)
    ci_lows.append(sr - ci[0])
    ci_highs.append(ci[1] - sr)
    colors_bar.append(COLORS[col])

    if col != bench_col:
        r2 = daily_returns_all[bench_col].dropna()
        sr1, sr2, z, p = jobson_korkie_test(r, r2)
        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
        print(f"  {PORTFOLIO_NAMES[col]:15s} vs Benchmark : "
              f"SR={sr1:.3f} vs {sr2:.3f} | z={z:+.3f} | p={p:.3f} {sig}")
        jk_results.append({'Portfolio': PORTFOLIO_NAMES[col],
                            'SR': round(sr1, 3), 'SR_bench': round(sr2, 3),
                            'z-stat': round(z, 3), 'p-value': round(p, 3),
                            'Sig': sig or 'n.s.'})

labels_bar = [PORTFOLIO_NAMES.get(c, c) for c in all_cols]

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(labels_bar, sharpe_vals, color=colors_bar,
       yerr=[ci_lows, ci_highs], capsize=6,
       error_kw={'elinewidth': 1.5, 'ecolor': 'black', 'capthick': 1.5},
       alpha=0.85, edgecolor='white', linewidth=0.5)
ax.axhline(0, color='black', lw=0.8, ls='--', alpha=0.4)
for i, (v, sig_str) in enumerate(zip(sharpe_vals,
        ['', ''] + [r['Sig'] for r in jk_results][::-1])):
    if sig_str and sig_str != 'n.s.':
        ax.text(i, v + ci_highs[i] + 0.03, sig_str,
                ha='center', va='bottom', fontsize=13, color='#333')
ax.set_title('[P1] Excess Sharpe ratio with 95% bootstrap CI\n'
             'Jobson-Korkie / Memmel — H0: SR equal to benchmark',
             fontsize=12)
ax.set_ylabel('Annualised Sharpe ratio (excess)')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/P1_sharpe_bootstrap.png', dpi=300)
plt.show()
plt.close()

df_jk = pd.DataFrame(jk_results)
df_jk.to_csv(f'{OUTPUTS_PATH}/tests/P1_jobson_korkie.csv', index=False)
results_summary['P1_JK'] = df_jk
print("  → Figure: P1_sharpe_bootstrap.png")

# =============================================================================
# [P2] JENSEN ALPHA — Security Market Line
# =============================================================================
print("\n" + "=" * 65)
print("[P2] JENSEN ALPHA — Security Market Line (HAC)")
print("=" * 65)

bench_excess  = excess_returns[bench_col]
alpha_results = []
betas, alphas_ann, alpha_ci_low, alpha_ci_high = [], [], [], []

for col in portfolios_to_test:
    port_excess = excess_returns[col]
    X   = sm.add_constant(bench_excess)
    res = sm.OLS(port_excess, X).fit(cov_type='HAC', cov_kwds={'maxlags': 5})

    alpha_d  = res.params['const']
    alpha_a  = alpha_d * TRADING_DAYS
    beta     = res.params[bench_col]
    t_alpha  = res.tvalues['const']
    p_alpha  = res.pvalues['const']
    ci       = res.conf_int(alpha=0.05).loc['const'] * TRADING_DAYS
    r2       = res.rsquared

    betas.append(beta)
    alphas_ann.append(alpha_a)
    alpha_ci_low.append(alpha_a - ci[0])
    alpha_ci_high.append(ci[1] - alpha_a)

    sig = "***" if p_alpha < 0.01 else "**" if p_alpha < 0.05 else "*" if p_alpha < 0.10 else ""
    print(f"  {PORTFOLIO_NAMES[col]:15s} : α={alpha_a:+.2%} "
          f"(t={t_alpha:+.2f}, p={p_alpha:.3f}{sig}) | β={beta:.3f} | R²={r2:.3f}")
    alpha_results.append({'Portfolio': PORTFOLIO_NAMES[col],
                           'Annualised Alpha': f"{alpha_a:+.2%}",
                           't-stat': round(t_alpha, 3),
                           'p-value': round(p_alpha, 3),
                           'Sig': sig or 'n.s.',
                           'Beta': round(beta, 3),
                           'R²': round(r2, 3)})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Left panel: Annualised alpha with CI
names_plot = [PORTFOLIO_NAMES[c] for c in portfolios_to_test]
cols_plot  = [COLORS[c] for c in portfolios_to_test]
ax1.barh(names_plot, alphas_ann,
         xerr=[alpha_ci_low, alpha_ci_high],
         color=cols_plot, alpha=0.85,
         error_kw={'elinewidth': 1.5, 'ecolor': 'black'})
ax1.axvline(0, color='black', lw=1, ls='--', alpha=0.5)
ax1.set_xlabel('Annualised alpha (excess)')
ax1.set_title("Jensen's Alpha (95% HAC CI)")
for i, (v, sig) in enumerate(zip(alphas_ann,
        [r['Sig'] for r in alpha_results])):
    ax1.text(v + (0.002 if v >= 0 else -0.002), i,
             sig if sig != 'n.s.' else '', va='center',
             ha='left' if v >= 0 else 'right', fontsize=13)

# Right panel: Security Market Line
beta_range = np.linspace(min(betas) - 0.1, max(betas) + 0.1, 100)
sml_y = [0 + b * (bench_excess.mean() * TRADING_DAYS) for b in beta_range]
ax2.plot(beta_range, sml_y, 'k--', lw=1.2, alpha=0.5, label='SML (α=0)')
for i, col in enumerate(portfolios_to_test):
    ann_ret = excess_returns[col].mean() * TRADING_DAYS
    ax2.scatter(betas[i], ann_ret,
                color=COLORS[col], s=120, zorder=5,
                label=PORTFOLIO_NAMES[col], edgecolors='white', linewidth=1)
    ax2.annotate(PORTFOLIO_NAMES[col],
                 (betas[i], ann_ret),
                 textcoords='offset points', xytext=(8, 4), fontsize=9)
ax2.set_xlabel('Beta (β)')
ax2.set_ylabel('Annualised excess return')
ax2.set_title('Security Market Line')
ax2.legend(fontsize=9)

fig.suptitle("[P2] Jensen's Alpha — CAPM regression with HAC correction (Newey-West)",
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/P2_jensen_alpha.png', dpi=300)
plt.show()
plt.close()

df_alpha = pd.DataFrame(alpha_results)
df_alpha.to_csv(f'{OUTPUTS_PATH}/tests/P2_jensen_alpha.csv', index=False)
results_summary['P2_Alpha'] = df_alpha
print("  → Figure: P2_jensen_alpha.png")

# =============================================================================
# [P3] ROLLING SHARPE — Temporal stability
# =============================================================================
print("\n" + "=" * 65)
print("[P3] ROLLING SHARPE — Temporal stability")
print("=" * 65)

def rolling_sharpe(returns, window=63, rf=rf_daily):
    rm = returns.rolling(window).mean()
    rs = returns.rolling(window).std()
    return ((rm - rf) / rs) * np.sqrt(TRADING_DAYS)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9), sharex=True)

# Top panel: Rolling Sharpe
for col in daily_returns_all.columns:
    rs = rolling_sharpe(daily_returns_all[col])
    ax1.plot(rs, label=PORTFOLIO_NAMES.get(col, col),
             color=COLORS[col],
             linewidth=2.2 if col == bl_col else 1.2, alpha=0.9)
ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.4)
ax1.fill_between(daily_returns_all.index,
                 rolling_sharpe(daily_returns_all[bl_col]), 0,
                 alpha=0.07, color=COLORS[bl_col])
ax1.set_ylabel('Annualised Sharpe ratio')
ax1.set_title('Rolling Sharpe ratio (63-day window)')
ax1.legend(loc='upper right', fontsize=9)

# Bottom panel: Drawdown
for col in daily_returns_all.columns:
    cum = (1 + daily_returns_all[col]).cumprod()
    dd  = (cum - cum.cummax()) / cum.cummax()
    ax2.plot(dd, label=PORTFOLIO_NAMES.get(col, col),
             color=COLORS[col],
             linewidth=2.0 if col == bl_col else 1.0, alpha=0.85)
ax2.fill_between(daily_returns_all.index,
                 (((1 + daily_returns_all[bl_col]).cumprod() /
                   (1 + daily_returns_all[bl_col]).cumprod().cummax()) - 1),
                 0, alpha=0.07, color=COLORS[bl_col])
ax2.set_ylabel('Drawdown')
ax2.set_xlabel('Date')
ax2.set_title('Drawdown')
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))

fig.suptitle('[P3] Temporal stability — Rolling Sharpe & Drawdown (2022-2023)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/P3_rolling_sharpe_drawdown.png', dpi=300)
plt.show()
plt.close()
print("  → Figure: P3_rolling_sharpe_drawdown.png")

# =============================================================================
# [P4] KOLMOGOROV-SMIRNOV — KDE + CDF comparison
# =============================================================================
print("\n" + "=" * 65)
print("[P4] KOLMOGOROV-SMIRNOV — Distribution comparison")
print("=" * 65)

ks_results = []
for col in portfolios_to_test:
    stat, p = ks_2samp(daily_returns_all[col].dropna(),
                        daily_returns_all[bench_col].dropna())
    sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    print(f"  {PORTFOLIO_NAMES[col]:15s} vs Benchmark : "
          f"KS={stat:.4f} | p={p:.3f} {sig}")
    ks_results.append({'Portfolio': PORTFOLIO_NAMES[col],
                        'KS stat': round(stat, 4),
                        'p-value': round(p, 3),
                        'Sig': sig or 'n.s.'})

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for idx, col in enumerate(portfolios_to_test):
    ax_kde = axes[idx]
    ax_cdf = axes[idx + 3]

    r1 = daily_returns_all[col].dropna()
    r2 = daily_returns_all[bench_col].dropna()
    stat, p = ks_2samp(r1, r2)

    # KDE
    sns.kdeplot(r1, ax=ax_kde, color=COLORS[col],
                fill=True, alpha=0.35, label=PORTFOLIO_NAMES[col])
    sns.kdeplot(r2, ax=ax_kde, color=COLORS[bench_col],
                fill=True, alpha=0.25, label='Benchmark', ls='--')
    ax_kde.set_title(f'{PORTFOLIO_NAMES[col]} — KDE\nKS={stat:.4f}, p={p:.3f}')
    ax_kde.set_xlabel('Daily return')
    ax_kde.legend(fontsize=8)

    # Empirical CDF
    x1 = np.sort(r1)
    x2 = np.sort(r2)
    ax_cdf.plot(x1, np.arange(1, len(x1)+1)/len(x1),
                color=COLORS[col], lw=1.5, label=PORTFOLIO_NAMES[col])
    ax_cdf.plot(x2, np.arange(1, len(x2)+1)/len(x2),
                color=COLORS[bench_col], lw=1.5, ls='--', label='Benchmark')
    all_x = np.sort(np.concatenate([x1, x2]))
    cdf1  = np.searchsorted(x1, all_x, side='right') / len(x1)
    cdf2  = np.searchsorted(x2, all_x, side='right') / len(x2)
    gap_idx = np.argmax(np.abs(cdf1 - cdf2))
    ax_cdf.annotate('',
                    xy=(all_x[gap_idx], cdf2[gap_idx]),
                    xytext=(all_x[gap_idx], cdf1[gap_idx]),
                    arrowprops=dict(arrowstyle='<->', color='red', lw=1.5))
    ax_cdf.text(all_x[gap_idx] + 0.001, (cdf1[gap_idx]+cdf2[gap_idx])/2,
                f'D={stat:.3f}', color='red', fontsize=8)
    ax_cdf.set_title(f'{PORTFOLIO_NAMES[col]} — Empirical CDF')
    ax_cdf.set_xlabel('Daily return')
    ax_cdf.legend(fontsize=8)

fig.suptitle('[P4] Kolmogorov-Smirnov — KDE and CDF vs Benchmark',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/P4_ks_distributions.png', dpi=300)
plt.show()
plt.close()

df_ks = pd.DataFrame(ks_results)
df_ks.to_csv(f'{OUTPUTS_PATH}/tests/P4_kolmogorov_smirnov.csv', index=False)
results_summary['P4_KS'] = df_ks
print("  → Figure: P4_ks_distributions.png")

# =============================================================================
# [P5] MANN-WHITNEY — Return boxplots
# =============================================================================
print("\n" + "=" * 65)
print("[P5] MANN-WHITNEY — Stochastic dominance")
print("=" * 65)

mw_results = []
for col in portfolios_to_test:
    stat, p = mannwhitneyu(daily_returns_all[col].dropna(),
                            daily_returns_all[bench_col].dropna(),
                            alternative='greater')
    sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    print(f"  {PORTFOLIO_NAMES[col]:15s} > Benchmark : "
          f"U={stat:.0f} | p={p:.3f} {sig}")
    mw_results.append({'Portfolio': PORTFOLIO_NAMES[col],
                        'U stat': round(stat, 0),
                        'p-value': round(p, 3),
                        'Sig': sig or 'n.s.'})

all_cols_ordered = [bench_col] + portfolios_to_test

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Violin plot
colors_ordered = [COLORS[c] for c in all_cols_ordered]
parts = ax1.violinplot(
    [daily_returns_all[c].dropna().values for c in all_cols_ordered],
    positions=range(len(all_cols_ordered)),
    showmedians=True, showextrema=True
)
for i, (pc, col) in enumerate(zip(parts['bodies'], colors_ordered)):
    pc.set_facecolor(col)
    pc.set_alpha(0.7)
parts['cmedians'].set_color('black')
ax1.set_xticks(range(len(all_cols_ordered)))
ax1.set_xticklabels([PORTFOLIO_NAMES.get(c, c) for c in all_cols_ordered],
                     rotation=10)
for i, r in enumerate(mw_results):
    if r['Sig'] != 'n.s.':
        ax1.text(i + 1, ax1.get_ylim()[1] * 0.92, r['Sig'],
                 ha='center', fontsize=13, color='darkred')
ax1.set_ylabel('Daily return')
ax1.set_title('Return distribution (violin)')

# Boxplot
ax2.boxplot(
    [daily_returns_all[c].dropna().values for c in all_cols_ordered],
    labels=[PORTFOLIO_NAMES.get(c, c) for c in all_cols_ordered],
    patch_artist=True,
    boxprops=dict(alpha=0.7),
    medianprops=dict(color='black', lw=2),
    flierprops=dict(marker='o', markersize=2, alpha=0.3)
)
for i, (patch, col) in enumerate(zip(ax2.patches, colors_ordered)):
    patch.set_facecolor(col)
ax2.set_ylabel('Daily return')
ax2.set_title('Return boxplots\n(*** p<0.01, ** p<0.05 vs Benchmark)')
for i, r in enumerate(mw_results):
    if r['Sig'] != 'n.s.':
        ax2.text(i + 2, ax2.get_ylim()[1] * 0.92, r['Sig'],
                 ha='center', fontsize=13, color='darkred')

fig.suptitle('[P5] Mann-Whitney — Stochastic dominance vs Benchmark',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/P5_mann_whitney.png', dpi=300)
plt.show()
plt.close()

df_mw = pd.DataFrame(mw_results)
df_mw.to_csv(f'{OUTPUTS_PATH}/tests/P5_mann_whitney.csv', index=False)
results_summary['P5_MW'] = df_mw
print("  → Figure: P5_mann_whitney.png")

# =============================================================================
# [S1] ADF — Signal over time + ADF statistic
# =============================================================================
print("\n" + "=" * 65)
print("[S1] ADF — Stationarity of FinBERT signal by asset")
print("=" * 65)

adf_results = []
fig, axes = plt.subplots(len(ASSETS), 1, figsize=(13, 3 * len(ASSETS)),
                          sharex=False)

for idx, asset in enumerate(ASSETS):
    sig_series = (panel_data[panel_data['entreprise'] == asset]
                  .set_index('trading_date')['signal_final'].dropna())
    if len(sig_series) < 20:
        continue

    adf_stat, p_val, lags, _, crit, _ = adfuller(sig_series, maxlag=5,
                                                   autolag='AIC')
    stationary = p_val < 0.05
    print(f"  {asset:10s} : ADF={adf_stat:.3f} | p={p_val:.3f} | "
          f"lags={lags} | "
          f"{'✓ Stationary' if stationary else '✗ Non-stationary'}")
    adf_results.append({'Asset': asset,
                         'ADF stat': round(adf_stat, 3),
                         'p-value': round(p_val, 3),
                         'Lags': lags,
                         'Stationary': 'Yes' if stationary else 'No',
                         'Crit. val. 5%': round(crit['5%'], 3)})

    ax = axes[idx]
    ax.plot(sig_series.index, sig_series.values,
            color=ASSET_COLORS[idx], lw=1.0, alpha=0.85)
    ax.axhline(0, color='black', lw=0.7, ls='--', alpha=0.4)
    ax.fill_between(sig_series.index, sig_series.values, 0,
                    where=(sig_series.values > 0),
                    alpha=0.2, color='green', label='Positive')
    ax.fill_between(sig_series.index, sig_series.values, 0,
                    where=(sig_series.values < 0),
                    alpha=0.2, color='red', label='Negative')
    color_stat = 'green' if stationary else 'red'
    status_str = '✓ Stationary' if stationary else '✗ Non-stationary'
    ax.set_title(f'{asset} — FinBERT Signal  |  '
                 f'ADF={adf_stat:.3f}, p={p_val:.3f} [{status_str}]',
                 color=color_stat, fontsize=11)
    ax.set_ylabel('z-score')

fig.suptitle('[S1] ADF — FinBERT signal by asset (2022-2023)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/S1_adf_signal.png', dpi=300)
plt.show()
plt.close()

df_adf = pd.DataFrame(adf_results)
df_adf.to_csv(f'{OUTPUTS_PATH}/tests/S1_adf.csv', index=False)
results_summary['S1_ADF'] = df_adf
print("  → Figure: S1_adf_signal.png")

# =============================================================================
# [S2] JARQUE-BERA — Histograms + QQ-plots
# =============================================================================
print("\n" + "=" * 65)
print("[S2] JARQUE-BERA — Normality of FinBERT signal")
print("=" * 65)

jb_results = []
fig, axes = plt.subplots(len(ASSETS), 2, figsize=(13, 3.5 * len(ASSETS)))

for idx, asset in enumerate(ASSETS):
    sig_series = (panel_data[panel_data['entreprise'] == asset]
                  .set_index('trading_date')['signal_final'].dropna())
    if len(sig_series) < 20:
        continue

    jb_stat, p_jb = jarque_bera(sig_series)
    sk   = skew(sig_series)
    kurt = kurtosis(sig_series)
    normal = p_jb > 0.05

    print(f"  {asset:10s} : skew={sk:+.3f} | kurt={kurt:+.3f} | "
          f"JB p={p_jb:.3f} {'(normal)' if normal else '(non-normal)'}")
    jb_results.append({'Asset': asset,
                        'Mean': round(sig_series.mean(), 3),
                        'Std': round(sig_series.std(), 3),
                        'Skewness': round(sk, 3),
                        'Kurtosis': round(kurt, 3),
                        'JB stat': round(jb_stat, 3),
                        'JB p-val': round(p_jb, 3),
                        'Normal': 'Yes' if normal else 'No'})

    # Histogram
    ax_h = axes[idx, 0]
    ax_h.hist(sig_series, bins=30, color=ASSET_COLORS[idx],
              alpha=0.75, edgecolor='white', density=True)
    x_range = np.linspace(sig_series.min(), sig_series.max(), 200)
    ax_h.plot(x_range,
              stats.norm.pdf(x_range, sig_series.mean(), sig_series.std()),
              'k--', lw=1.5, label='Theoretical normal')
    ax_h.set_title(f'{asset} — Histogram\n'
                   f'skew={sk:+.2f}, kurt={kurt:+.2f}, JB p={p_jb:.3f}',
                   fontsize=10)
    ax_h.legend(fontsize=8)

    # QQ-plot
    ax_q = axes[idx, 1]
    (osm, osr), (slope, intercept, r) = stats.probplot(sig_series, dist='norm')
    ax_q.scatter(osm, osr, color=ASSET_COLORS[idx], s=8, alpha=0.6)
    ax_q.plot(osm, slope * np.array(osm) + intercept, 'k--', lw=1.5)
    ax_q.set_title(f'{asset} — QQ-plot (normal)\nR²={r**2:.3f}', fontsize=10)
    ax_q.set_xlabel('Theoretical quantiles')
    ax_q.set_ylabel('Observed quantiles')

fig.suptitle('[S2] Jarque-Bera — Normality of FinBERT signal by asset',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/S2_jarque_bera.png', dpi=300)
plt.show()
plt.close()

df_jb = pd.DataFrame(jb_results)
df_jb.to_csv(f'{OUTPUTS_PATH}/tests/S2_jarque_bera.csv', index=False)
results_summary['S2_JB'] = df_jb
print("  → Figure: S2_jarque_bera.png")

# =============================================================================
# [S3] GRANGER — p-value heatmap by asset / lag
# =============================================================================
print("\n" + "=" * 65)
print("[S3] GRANGER — Causality signal → returns")
print("=" * 65)

granger_results = []
granger_pval_matrix = pd.DataFrame(index=ASSETS, columns=range(1, 6),
                                    dtype=float)

for asset in ASSETS:
    sig_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['signal_final'])
    ret_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['log_return'])
    df_g  = pd.DataFrame({'ret_t1': ret_s.shift(-1),
                           'signal_t': sig_s}).dropna()
    if len(df_g) < 30:
        continue
    print(f"\n  {asset}:")
    try:
        gc_res = grangercausalitytests(df_g[['ret_t1', 'signal_t']],
                                        maxlag=5, verbose=False)
        for lag, result in gc_res.items():
            f_stat = result[0]['ssr_ftest'][0]
            p_f    = result[0]['ssr_ftest'][1]
            sig    = "***" if p_f < 0.01 else "**" if p_f < 0.05 else "*" if p_f < 0.10 else ""
            print(f"    Lag {lag} : F={f_stat:.3f} | p={p_f:.3f} {sig}")
            granger_pval_matrix.loc[asset, lag] = p_f
            granger_results.append({'Asset': asset, 'Lag': lag,
                                     'F-stat': round(f_stat, 3),
                                     'p-value': round(p_f, 3),
                                     'Causality': sig or 'n.s.'})
    except Exception as e:
        print(f"    Error: {e}")

fig, ax = plt.subplots(figsize=(9, 5))
granger_pval_matrix = granger_pval_matrix.astype(float)
mask = granger_pval_matrix.isna()
cmap = sns.color_palette("RdYlGn_r", as_cmap=True)
sns.heatmap(granger_pval_matrix, annot=True, fmt='.3f',
            cmap=cmap, vmin=0, vmax=0.2,
            linewidths=0.5, ax=ax, mask=mask,
            cbar_kws={'label': 'p-value'})

for i, asset in enumerate(granger_pval_matrix.index):
    for j, lag in enumerate(granger_pval_matrix.columns):
        val = granger_pval_matrix.loc[asset, lag]
        if not np.isnan(val):
            sig = '***' if val < 0.01 else '**' if val < 0.05 else '*' if val < 0.10 else ''
            if sig:
                ax.text(j + 0.5, i + 0.75, sig,
                        ha='center', va='center', fontsize=11,
                        color='black', fontweight='bold')

ax.set_xlabel('Lag (days)')
ax.set_ylabel('Asset')
ax.set_title('[S3] Granger — p-values (F-test) signal → return J+1\n'
             'Green zones = significant causality',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/S3_granger_heatmap.png', dpi=300)
plt.show()
plt.close()

df_granger = pd.DataFrame(granger_results)
df_granger.to_csv(f'{OUTPUTS_PATH}/tests/S3_granger.csv', index=False)
results_summary['S3_Granger'] = df_granger
print("  → Figure: S3_granger_heatmap.png")

# =============================================================================
# [S4] PREDICTIVE REGRESSION — Signal vs cumulative return J+1/5/10/21 (HAC)
#
#  Extension motivated by multi-horizon hit rate analysis (ABL_execution.py):
#  tactical trades show delayed directional content at J+10/J+21 (hit rate
#  77.8%, p=0.090). Testing β across horizons formalises this observation.
#
#  Specification:
#    cum_ret_{t→t+h} = α + β × signal_t + ε_t   (HAC, maxlags=3)
#  where cum_ret_{t→t+h} = Π_{k=1}^{h}(1 + r_{t+k}) − 1
#
#  References:
#    Sprenger et al. (2014) — predictability horizon ~5 days
#    Pesaran & Timmermann (1992) — directional predictability framework
# =============================================================================
print("\n" + "=" * 65)
print("[S4] PREDICTIVE REGRESSION — Signal → cum. return J+1/5/10/21 (HAC)")
print("=" * 65)

REG_HORIZONS = [1, 5, 10, 21]
reg_results  = []

# ── Figure : scatter J+1 (kept for visual consistency) ──────────────────────
fig_scatter, axes_scatter = plt.subplots(
    1, len(ASSETS), figsize=(4 * len(ASSETS), 5), sharey=False
)

# ── Figure : β by horizon (main addition) ───────────────────────────────────
fig_horizon, axes_h = plt.subplots(
    len(ASSETS), 1, figsize=(10, 3.5 * len(ASSETS)), sharex=True
)

print(f"\n  {'Asset':<10} {'Horizon':>8} {'β':>10} {'t-stat':>8} {'p-value':>8} {'Sig':>5} {'R²':>8}")
print("  " + "─" * 58)

for idx, asset in enumerate(ASSETS):
    sig_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['signal_final'])
    ret_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['log_return'])

    # Build cumulative return series for each horizon
    cum_rets = {}
    for h in REG_HORIZONS:
        # Cumulative simple return over h days forward: (1+r1)(1+r2)...−1
        simple_s = np.exp(ret_s) - 1
        cum_h    = simple_s.rolling(h).sum().shift(-h)   # approximate; exact below
        # Exact compound:
        cum_h_exact = pd.Series(index=ret_s.index, dtype=float)
        for t_idx in range(len(ret_s) - h):
            window_rets = simple_s.iloc[t_idx + 1: t_idx + 1 + h]
            cum_h_exact.iloc[t_idx] = (1 + window_rets).prod() - 1
        cum_rets[h] = cum_h_exact

    betas_asset, pvals_asset, sigs_asset = [], [], []

    for h in REG_HORIZONS:
        df_r = pd.DataFrame({
            'cum_ret': cum_rets[h],
            'signal':  sig_s
        }).dropna()

        if len(df_r) < 30:
            betas_asset.append(np.nan)
            pvals_asset.append(np.nan)
            sigs_asset.append('')
            continue

        X   = sm.add_constant(df_r['signal'])
        res = sm.OLS(df_r['cum_ret'], X).fit(
            cov_type='HAC', cov_kwds={'maxlags': min(h, 5)}
        )
        beta   = res.params['signal']
        t_beta = res.tvalues['signal']
        p_beta = res.pvalues['signal']
        r2     = res.rsquared
        sig    = "***" if p_beta < 0.01 else "**" if p_beta < 0.05 else "*" if p_beta < 0.10 else ""

        print(f"  {asset:<10} {'J+' + str(h):>8} {beta:>+10.5f} "
              f"{t_beta:>8.3f} {p_beta:>8.3f} {sig:>5} {r2:>8.5f}")

        betas_asset.append(beta)
        pvals_asset.append(p_beta)
        sigs_asset.append(sig)

        reg_results.append({
            'Asset':   asset,
            'Horizon': f'J+{h}',
            'β':       round(beta, 5),
            't-stat':  round(t_beta, 3),
            'p-value': round(p_beta, 3),
            'Sig':     sig or 'n.s.',
            'R²':      round(r2, 5)
        })

    print("  " + "─" * 58)

    # ── Scatter at J+1 (kept for visual comparison) ─────────────────────────
    df_j1 = pd.DataFrame({
        'cum_ret': cum_rets[1], 'signal': sig_s
    }).dropna()
    ax_sc = axes_scatter[idx]
    if len(df_j1) > 10:
        X_j1   = sm.add_constant(df_j1['signal'])
        res_j1 = sm.OLS(df_j1['cum_ret'], X_j1).fit(
            cov_type='HAC', cov_kwds={'maxlags': 3}
        )
        ax_sc.scatter(df_j1['signal'], df_j1['cum_ret'],
                      color=ASSET_COLORS[idx], alpha=0.35, s=12)
        x_line = np.linspace(df_j1['signal'].min(), df_j1['signal'].max(), 100)
        ax_sc.plot(x_line,
                   res_j1.params['const'] + res_j1.params['signal'] * x_line,
                   color='black', lw=1.8)
        b1, p1 = res_j1.params['signal'], res_j1.pvalues['signal']
        s1 = "***" if p1 < 0.01 else "**" if p1 < 0.05 else "*" if p1 < 0.10 else ""
        c1 = 'green' if p1 < 0.05 else 'gray'
        ax_sc.set_title(f'{asset}\nβ={b1:+.4f}{s1} | p={p1:.3f}',
                        fontsize=9, color=c1)
    ax_sc.axhline(0, color='gray', lw=0.6, ls='--', alpha=0.5)
    ax_sc.axvline(0, color='gray', lw=0.6, ls='--', alpha=0.5)
    ax_sc.set_xlabel('FinBERT signal (t)')
    ax_sc.set_ylabel('Return t+1' if idx == 0 else '')

    # ── β by horizon plot ────────────────────────────────────────────────────
    ax_h = axes_h[idx]
    h_labels = [f'J+{h}' for h in REG_HORIZONS]
    bar_colors = ['#27ae60' if b > 0 else '#e74c3c'
                  for b in [b if not np.isnan(b) else 0 for b in betas_asset]]
    bars_h = ax_h.bar(h_labels, betas_asset, color=bar_colors, alpha=0.82,
                      edgecolor='white', linewidth=0.5)
    ax_h.axhline(0, color='black', lw=0.8, ls='--', alpha=0.45)
    for bar, sig, p in zip(bars_h, sigs_asset, pvals_asset):
        if sig and not np.isnan(p):
            yoff = bar.get_height() + 1e-5 if bar.get_height() >= 0 else bar.get_height() - 1e-5
            va   = 'bottom' if bar.get_height() >= 0 else 'top'
            ax_h.text(bar.get_x() + bar.get_width() / 2, yoff,
                      sig, ha='center', va=va, fontsize=11, color='#222222',
                      fontweight='bold')
    ax_h.set_ylabel(f'β ({asset})', fontsize=9)
    ax_h.set_title(f'{asset} — β by horizon  '
                   f'(*** p<0.01 / ** p<0.05 / * p<0.10)',
                   fontsize=9)
    ax_h.grid(axis='y', alpha=0.3)
    ax_h.spines[['top', 'right']].set_visible(False)

fig_scatter.suptitle('[S4] Predictive OLS regression (HAC) — Signal t → Return t+1\n'
                     '(scatter at J+1; see β-by-horizon figure for J+5/10/21)',
                     fontsize=12, fontweight='bold')
fig_scatter.tight_layout()
fig_scatter.savefig(f'{OUTPUTS_PATH}/tests/S4_regression_scatter.png', dpi=300)
plt.close(fig_scatter)

fig_horizon.suptitle('[S4] Predictive regression — β by horizon (J+1 / J+5 / J+10 / J+21)\n'
                     'Signal_t → Cumulative return_{t→t+h}  |  HAC correction',
                     fontsize=12, fontweight='bold')
fig_horizon.tight_layout()
fig_horizon.savefig(f'{OUTPUTS_PATH}/tests/S4_regression_horizons.png', dpi=300)
plt.close(fig_horizon)

df_reg = pd.DataFrame(reg_results)
df_reg.to_csv(f'{OUTPUTS_PATH}/tests/S4_regression_predictive.csv', index=False)
results_summary['S4_Reg'] = df_reg
print("  → Figure: S4_regression_scatter.png")
print("  → Figure: S4_regression_horizons.png")
print("  → CSV:    S4_regression_predictive.csv (all horizons)")

# =============================================================================
# [S5] LAGGED CORRELATIONS — Barplot rho by horizon (t, t+1, t+5, t+10, t+21)
#
#  Extended from (t, t+1, t+5) to include (t+10, t+21) to align with:
#    - Multi-horizon hit rate results showing peak effect at J+10/J+21
#    - S4 multi-horizon regression (β by horizon)
# =============================================================================
print("\n" + "=" * 65)
print("[S5] CORRELATIONS — Signal vs returns (t, t+1, t+5, t+10, t+21)")
print("=" * 65)

corr_results = []
horizons     = {
    't (contemporaneous)': 0,
    't+1':  -1,
    't+5':  -5,
    't+10': -10,
    't+21': -21,
}
corr_matrix  = {h: [] for h in horizons}
sig_matrix   = {h: [] for h in horizons}

def rho_pval(rho, n):
    t = rho * np.sqrt(n - 2) / np.sqrt(max(1 - rho**2, 1e-10))
    return 2 * (1 - stats.t.cdf(abs(t), df=n - 2))

for asset in ASSETS:
    sig_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['signal_final'])
    ret_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['log_return'])
    df_c  = pd.DataFrame({'ret': ret_s, 'sig': sig_s}).dropna()
    n     = len(df_c)

    row = {'Asset': asset}
    for h_name, shift in horizons.items():
        rho = df_c['sig'].corr(df_c['ret'].shift(shift))
        p   = rho_pval(rho, n)
        corr_matrix[h_name].append(rho)
        sig_matrix[h_name].append(
            '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.10 else '')
        row[f'ρ {h_name}'] = round(rho, 3)
        row[f'p {h_name}'] = round(p, 3)
    corr_results.append(row)
    print(f"  {asset:10s} : " +
          " | ".join([f"ρ({h})={corr_matrix[h][-1]:+.3f}"
                      for h in horizons]))

# ── Figure : barplot all horizons ────────────────────────────────────────────
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(13, 10))

x     = np.arange(len(ASSETS))
n_h   = len(horizons)
width = 0.15
h_colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']

for i, (h_name, h_col) in enumerate(zip(horizons, h_colors)):
    rhos = corr_matrix[h_name]
    sigs = sig_matrix[h_name]
    offset = (i - n_h / 2 + 0.5) * width
    bars = ax_top.bar(x + offset, rhos, width,
                      label=h_name, color=h_col, alpha=0.82,
                      edgecolor='white', linewidth=0.4)
    for bar, s in zip(bars, sigs):
        if s:
            ypos = bar.get_height() + (0.003 if bar.get_height() >= 0
                                       else -0.009)
            ax_top.text(bar.get_x() + bar.get_width()/2, ypos, s,
                        ha='center', va='bottom', fontsize=9, color='black')

ax_top.axhline(0, color='black', lw=0.8, ls='--', alpha=0.4)
ax_top.set_xticks(x)
ax_top.set_xticklabels(ASSETS)
ax_top.set_ylabel('Pearson correlation (ρ)')
ax_top.set_title('[S5] FinBERT signal / return correlation by horizon\n'
                 '*** p<0.01, ** p<0.05, * p<0.10',
                 fontsize=12, fontweight='bold')
ax_top.legend(loc='upper right', fontsize=9)
ax_top.spines[['top', 'right']].set_visible(False)

# ── Heatmap panel : rho × asset × horizon ───────────────────────────────────
rho_df = pd.DataFrame(
    {h: corr_matrix[h] for h in horizons},
    index=ASSETS
)
rho_df.columns = list(horizons.keys())

sns.heatmap(
    rho_df.T, annot=True, fmt='.3f',
    cmap='RdBu_r', center=0, vmin=-0.15, vmax=0.15,
    linewidths=0.5, ax=ax_bot,
    annot_kws={'size': 10}
)
# Add significance stars on heatmap
for i, h_name in enumerate(horizons):
    for j, asset in enumerate(ASSETS):
        s = sig_matrix[h_name][j]
        if s:
            ax_bot.text(j + 0.5, i + 0.75, s,
                        ha='center', va='center',
                        fontsize=9, color='black', fontweight='bold')

ax_bot.set_title('Correlation heatmap — ρ(signal_t, return_{t+h}) by asset and horizon',
                 fontsize=11, fontweight='bold')
ax_bot.set_xlabel('Asset')
ax_bot.set_ylabel('Horizon')

plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/S5_correlations.png', dpi=300)
plt.show()
plt.close()

df_corr = pd.DataFrame(corr_results)
df_corr.to_csv(f'{OUTPUTS_PATH}/tests/S5_correlations.csv', index=False)
results_summary['S5_Corr'] = df_corr
print("  → Figure: S5_correlations.png (barplot + heatmap)")
print("  → CSV:    S5_correlations.csv (t, t+1, t+5, t+10, t+21)")

# =============================================================================
# [S6] CONDITIONAL REGRESSION + CHOW TEST — Tails vs normal regime
# =============================================================================
print("\n" + "=" * 65)
print("[S6] CONDITIONAL REGRESSION — Signal in tails (|z| > 1.5)")
print("=" * 65)

THRESHOLD = 1.5
chow_results = []

fig, axes = plt.subplots(2, len(ASSETS), figsize=(4.5 * len(ASSETS), 10))

for idx, asset in enumerate(ASSETS):
    sig_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['signal_final'])
    ret_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['log_return'])

    df_all = pd.DataFrame({'ret_t1': ret_s.shift(-1),
                            'signal': sig_s}).dropna()

    mask_tail   = df_all['signal'].abs() > THRESHOLD
    mask_normal = ~mask_tail
    df_tail     = df_all[mask_tail]
    df_normal   = df_all[mask_normal]

    print(f"\n  {asset}: {mask_tail.sum()} tactical days "
          f"({mask_tail.mean():.1%}) | {mask_normal.sum()} normal days")

    def ols_hac(df, label):
        if len(df) < 10:
            return None, None, None, None
        X   = sm.add_constant(df['signal'])
        res = sm.OLS(df['ret_t1'], X).fit(cov_type='HAC',
                                            cov_kwds={'maxlags': 3})
        return (res.params['signal'], res.tvalues['signal'],
                res.pvalues['signal'], res.rsquared)

    b_tail,   t_tail,   p_tail,   r2_tail   = ols_hac(df_tail,   'tails')
    b_normal, t_normal, p_normal, r2_normal = ols_hac(df_normal, 'normal')

    # Chow test (1960) — H0: beta_tails = beta_normal
    df_all2 = df_all.copy()
    df_all2['D']   = (df_all2['signal'].abs() > THRESHOLD).astype(int)
    df_all2['D_s'] = df_all2['D'] * df_all2['signal']
    X_chow  = sm.add_constant(df_all2[['signal', 'D', 'D_s']])
    res_chow = sm.OLS(df_all2['ret_t1'], X_chow).fit(
        cov_type='HAC', cov_kwds={'maxlags': 3})
    p_chow = res_chow.pvalues.get('D_s', np.nan)
    t_chow = res_chow.tvalues.get('D_s', np.nan)

    sig_t = "***" if (p_tail   or 1) < 0.01 else "**" if (p_tail   or 1) < 0.05 else "*" if (p_tail   or 1) < 0.10 else ""
    sig_n = "***" if (p_normal or 1) < 0.01 else "**" if (p_normal or 1) < 0.05 else "*" if (p_normal or 1) < 0.10 else ""
    sig_c = "***" if p_chow < 0.01 else "**" if p_chow < 0.05 else "*" if p_chow < 0.10 else ""

    if b_tail is not None:
        print(f"    β tails  : {b_tail:+.5f} (t={t_tail:+.2f}, p={p_tail:.3f}{sig_t}) | R²={r2_tail:.4f}")
    else:
        print(f"    β tails  : N/A (insufficient observations in tails)")
    if b_normal is not None:
        print(f"    β normal : {b_normal:+.5f} (t={t_normal:+.2f}, p={p_normal:.3f}{sig_n}) | R²={r2_normal:.4f}")
    print(f"    Chow test: t={t_chow:+.2f}, p={p_chow:.3f}{sig_c} "
          f"{'→ DISTINCT regimes' if p_chow < 0.10 else '→ similar regimes'}")

    chow_results.append({'Asset': asset,
                          'N_tactical': int(mask_tail.sum()),
                          'β tails': round(b_tail or 0, 5),
                          't tails': round(t_tail or 0, 3),
                          'p tails': round(p_tail or 1, 3),
                          'Sig tails': sig_t or 'n.s.',
                          'β normal': round(b_normal or 0, 5),
                          't normal': round(t_normal or 0, 3),
                          'p normal': round(p_normal or 1, 3),
                          'Sig normal': sig_n or 'n.s.',
                          'p Chow': round(p_chow, 3),
                          'Sig Chow': sig_c or 'n.s.'})

    # Graphs
    ax_top = axes[0, idx]
    if len(df_tail) > 0:
        ax_top.scatter(df_tail['signal'], df_tail['ret_t1'],
                       color=ASSET_COLORS[idx], alpha=0.5, s=20,
                       label=f'|z|>{THRESHOLD}')
        if b_tail is not None:
            x_r = np.linspace(df_tail['signal'].min(),
                              df_tail['signal'].max(), 100)
            res_tmp = sm.OLS(df_tail['ret_t1'],
                             sm.add_constant(df_tail['signal'])).fit()
            ax_top.plot(x_r,
                        res_tmp.params['const'] + res_tmp.params['signal'] * x_r,
                        'k-', lw=2)
    ax_top.axhline(0, color='gray', lw=0.6, ls='--', alpha=0.5)
    ax_top.axvline(0, color='gray', lw=0.6, ls='--', alpha=0.5)
    if b_tail is not None:
        c_sig = 'green' if p_tail < 0.10 else 'gray'
        title_tail = f'β={b_tail:+.4f} {sig_t}, p={p_tail:.3f}'
    else:
        c_sig = 'gray'
        title_tail = 'N/A (n insufficient)'
    ax_top.set_title(f'{asset} — Tails (|z|>{THRESHOLD})\n{title_tail}',
                     fontsize=9, color=c_sig)
    ax_top.set_xlabel('Signal (t)')
    ax_top.set_ylabel('Return t+1' if idx == 0 else '')

    ax_bot = axes[1, idx]
    if len(df_normal) > 0:
        ax_bot.scatter(df_normal['signal'], df_normal['ret_t1'],
                       color='#aaaaaa', alpha=0.3, s=12,
                       label=f'|z|≤{THRESHOLD}')
        if b_normal is not None:
            x_r = np.linspace(df_normal['signal'].min(),
                              df_normal['signal'].max(), 100)
            res_tmp = sm.OLS(df_normal['ret_t1'],
                             sm.add_constant(df_normal['signal'])).fit()
            ax_bot.plot(x_r,
                        res_tmp.params['const'] + res_tmp.params['signal'] * x_r,
                        'k-', lw=2)
    ax_bot.axhline(0, color='gray', lw=0.6, ls='--', alpha=0.5)
    ax_bot.axvline(0, color='gray', lw=0.6, ls='--', alpha=0.5)
    chow_str = f'Chow p={p_chow:.3f}{sig_c}'
    title_normal = f'β={b_normal:+.4f} {sig_n}' if b_normal is not None else 'N/A'
    ax_bot.set_title(f'{asset} — Normal regime\n{title_normal} | {chow_str}',
                     fontsize=9)
    ax_bot.set_xlabel('Signal (t)')
    ax_bot.set_ylabel('Return t+1' if idx == 0 else '')

fig.suptitle(f'[S6] Conditional regression — Tails (|z|>{THRESHOLD}) vs Normal regime\n'
             'Black line = OLS regression | Chow test: H0: β_tails = β_normal',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/S6_regression_conditionnelle.png', dpi=300)
plt.show()
plt.close()

df_chow = pd.DataFrame(chow_results)
df_chow.to_csv(f'{OUTPUTS_PATH}/tests/S6_regression_conditionnelle.csv', index=False)
results_summary['S6_Chow'] = df_chow
print("  → Figure: S6_regression_conditionnelle.png")

# =============================================================================
# [S7] EVENT STUDY — Conditional returns by signal regime
# =============================================================================
print("\n" + "=" * 65)
print("[S7] EVENT STUDY — Returns t+1 and t+5 conditional on signal")
print("=" * 65)

event_results = []
fig, axes = plt.subplots(2, len(ASSETS), figsize=(4.5 * len(ASSETS), 9))

for idx, asset in enumerate(ASSETS):
    sig_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['signal_final'])
    ret_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['log_return'])

    df_ev = pd.DataFrame({
        'ret_t1': ret_s.shift(-1),
        'ret_t5': ret_s.rolling(5).sum().shift(-5),
        'signal': sig_s
    }).dropna()

    cond_pos    = df_ev['signal'] >  THRESHOLD
    cond_neg    = df_ev['signal'] < -THRESHOLD
    cond_normal = df_ev['signal'].abs() <= THRESHOLD

    regimes = {
        f'z > +{THRESHOLD}':  df_ev[cond_pos],
        f'|z| ≤ {THRESHOLD}': df_ev[cond_normal],
        f'z < -{THRESHOLD}':  df_ev[cond_neg],
    }
    colors_ev = ['#27ae60', '#95a5a6', '#e74c3c']

    print(f"\n  {asset}:")
    row = {'Asset': asset}
    means_t1, means_t5, ns = [], [], []

    for (label, df_r), col in zip(regimes.items(), colors_ev):
        n     = len(df_r)
        m_t1  = df_r['ret_t1'].mean() if n > 0 else np.nan
        m_t5  = df_r['ret_t5'].mean() if n > 0 else np.nan

        if n > 5:
            t_s, p_s = stats.ttest_1samp(df_r['ret_t1'].dropna(), 0)
            sig = "***" if p_s < 0.01 else "**" if p_s < 0.05 else "*" if p_s < 0.10 else ""
        else:
            t_s, p_s, sig = np.nan, np.nan, ""

        print(f"    {label:20s} (n={n:3d}) : "
              f"μ(t+1)={m_t1:+.4f}{sig} | μ(t+5)={m_t5:+.4f}")

        means_t1.append(m_t1)
        means_t5.append(m_t5)
        ns.append(n)
        row[f'n_{label}']    = n
        row[f'μt+1_{label}'] = round(m_t1 or 0, 5)
        row[f'μt+5_{label}'] = round(m_t5 or 0, 5)
        row[f'p_{label}']    = round(p_s or 1, 3)
        row[f'sig_{label}']  = sig or 'n.s.'
    event_results.append(row)

    labels_ev = [f'z>+{THRESHOLD}', f'|z|≤{THRESHOLD}', f'z<-{THRESHOLD}']

    ax1 = axes[0, idx]
    bars = ax1.bar(labels_ev, means_t1, color=colors_ev, alpha=0.8,
                   edgecolor='white')
    ax1.axhline(0, color='black', lw=0.8, ls='--', alpha=0.5)
    for b, n, sig in zip(bars, ns,
                          [row.get(f'sig_{k}', '') for k in
                           [f'z > +{THRESHOLD}', f'|z| ≤ {THRESHOLD}',
                            f'z < -{THRESHOLD}']]):
        if sig and sig != 'n.s.':
            ax1.text(b.get_x() + b.get_width()/2,
                     b.get_height() + (0.0003 if b.get_height() >= 0
                                       else -0.0006),
                     sig, ha='center', va='bottom', fontsize=12)
        ax1.text(b.get_x() + b.get_width()/2,
                 ax1.get_ylim()[0] + 0.0001,
                 f'n={n}', ha='center', va='bottom', fontsize=8, color='gray')
    ax1.set_title(f'{asset} — Mean return t+1', fontsize=9)
    ax1.set_ylabel('Mean log-return' if idx == 0 else '')
    ax1.tick_params(axis='x', labelsize=8)

    ax2 = axes[1, idx]
    ax2.bar(labels_ev, means_t5, color=colors_ev, alpha=0.8, edgecolor='white')
    ax2.axhline(0, color='black', lw=0.8, ls='--', alpha=0.5)
    ax2.set_title(f'{asset} — Mean return t+5 (cumulative)', fontsize=9)
    ax2.set_ylabel('Cumulative log-return' if idx == 0 else '')
    ax2.tick_params(axis='x', labelsize=8)

fig.suptitle(f'[S7] Event study — Mean returns conditional on signal regime\n'
             'Green = strong positive signal | Grey = normal | Red = strong negative signal',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/S7_event_study.png', dpi=300)
plt.show()
plt.close()

df_event = pd.DataFrame(event_results)
df_event.to_csv(f'{OUTPUTS_PATH}/tests/S7_event_study.csv', index=False)
results_summary['S7_Event'] = df_event
print("  → Figure: S7_event_study.png")

# =============================================================================
# [S8] BINOMIAL TEST — Directional accuracy rate in tails
# =============================================================================
print("\n" + "=" * 65)
print(f"[S8] BINOMIAL TEST — Directional accuracy (|z| > {THRESHOLD})")
print("=" * 65)

binom_results = []
fig, (ax_rate, ax_pval) = plt.subplots(1, 2, figsize=(13, 5))
x_pos    = np.arange(len(ASSETS))
rates    = []
ci_lows  = []
ci_highs = []
pvals    = []
colors_b = []

for idx, asset in enumerate(ASSETS):
    sig_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['signal_final'])
    ret_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['log_return'])

    df_b = pd.DataFrame({'ret_t1': ret_s.shift(-1),
                          'signal': sig_s}).dropna()

    df_tact = df_b[df_b['signal'].abs() > THRESHOLD].copy()
    n = len(df_tact)

    if n < 5:
        print(f"  {asset:10s}: insufficient data (n={n})")
        rates.append(np.nan); ci_lows.append(0); ci_highs.append(0)
        pvals.append(1); colors_b.append('#aaaaaa')
        continue

    correct = ((df_tact['signal'] > 0) & (df_tact['ret_t1'] > 0)) | \
              ((df_tact['signal'] < 0) & (df_tact['ret_t1'] < 0))
    k = correct.sum()
    rate = k / n

    result_binom = stats.binomtest(k, n, p=0.5, alternative='greater')
    p_binom      = result_binom.pvalue
    sig = "***" if p_binom < 0.01 else "**" if p_binom < 0.05 else "*" if p_binom < 0.10 else ""

    z_95   = 1.96
    denom  = 1 + z_95**2 / n
    center = (rate + z_95**2 / (2*n)) / denom
    half   = z_95 * np.sqrt(rate*(1-rate)/n + z_95**2/(4*n**2)) / denom
    ci_low  = max(0, center - half)
    ci_high = min(1, center + half)

    color_b = '#27ae60' if rate > 0.5 else '#e74c3c'
    print(f"  {asset:10s}: n={n:3d} | correct={k:3d} "
          f"({rate:.1%}) | p_binom={p_binom:.3f}{sig}")

    rates.append(rate)
    ci_lows.append(rate - ci_low)
    ci_highs.append(ci_high - rate)
    pvals.append(p_binom)
    colors_b.append(color_b)

    binom_results.append({'Asset': asset, 'N tactical': n,
                           'Correct': int(k), 'Rate': round(rate, 3),
                           'CI_low': round(ci_low, 3), 'CI_high': round(ci_high, 3),
                           'p_binomial': round(p_binom, 3),
                           'Sig': sig or 'n.s.'})

valid = [i for i, r in enumerate(rates) if not np.isnan(r)]
x_v   = [x_pos[i] for i in valid]
r_v   = [rates[i] for i in valid]
cl_v  = [ci_lows[i] for i in valid]
ch_v  = [ci_highs[i] for i in valid]
c_v   = [colors_b[i] for i in valid]

ax_rate.bar(x_v, r_v, color=c_v, alpha=0.8, edgecolor='white',
            yerr=[cl_v, ch_v], capsize=6,
            error_kw={'elinewidth': 1.5, 'ecolor': 'black'})
ax_rate.axhline(0.5, color='black', lw=1.5, ls='--', alpha=0.7,
                label='Random (50%)')
ax_rate.set_xticks(x_pos)
ax_rate.set_xticklabels(ASSETS)
ax_rate.set_ylabel('Correct prediction rate')
ax_rate.set_ylim(0.3, 0.8)
ax_rate.set_title(f'Directional accuracy (|z|>{THRESHOLD})\nWilson 95% CI')
ax_rate.legend()
for r in binom_results:
    i = ASSETS.index(r['Asset'])
    if r['Sig'] != 'n.s.':
        ax_rate.text(i, r['CI_high'] + 0.015, r['Sig'],
                     ha='center', fontsize=13, color='black')

p_v   = [pvals[i] for i in valid]
ax_pval.bar(x_v, p_v, color=c_v, alpha=0.8, edgecolor='white')
ax_pval.axhline(0.10, color='orange', lw=1.2, ls='--', label='α=10%')
ax_pval.axhline(0.05, color='red',    lw=1.2, ls='--', label='α=5%')
ax_pval.axhline(0.01, color='darkred',lw=1.2, ls='--', label='α=1%')
ax_pval.set_xticks(x_pos)
ax_pval.set_xticklabels(ASSETS)
ax_pval.set_ylabel('p-value')
ax_pval.set_title('Binomial test p-values\nH0: accuracy rate = 50% (random)')
ax_pval.legend(fontsize=9)

fig.suptitle(f'[S8] Binomial test — Directional accuracy of FinBERT signal (|z|>{THRESHOLD})\n'
             'Green = rate > 50% | Red = rate < 50%',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/S8_binomial.png', dpi=300)
plt.show()
plt.close()

df_binom = pd.DataFrame(binom_results)
df_binom.to_csv(f'{OUTPUTS_PATH}/tests/S8_binomial.csv', index=False)
results_summary['S8_Binom'] = df_binom
print("  → Figure: S8_binomial.png")

# =============================================================================
# [S9] SEPARATE REGRESSION — Positive vs negative tails
# =============================================================================
print("\n" + "=" * 65)
print(f"[S9] TAIL ASYMMETRY — z > +{THRESHOLD} vs z < -{THRESHOLD}")
print("=" * 65)

asym_results = []
fig, axes = plt.subplots(2, len(ASSETS), figsize=(4.5 * len(ASSETS), 10))

for idx, asset in enumerate(ASSETS):
    sig_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['signal_final'])
    ret_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['log_return'])

    df_all = pd.DataFrame({'ret_t1': ret_s.shift(-1),
                            'signal': sig_s}).dropna()

    df_pos = df_all[df_all['signal'] >  THRESHOLD]
    df_neg = df_all[df_all['signal'] < -THRESHOLD]

    n_pos, n_neg = len(df_pos), len(df_neg)
    print(f"\n  {asset}: {n_pos} days z>+{THRESHOLD} | {n_neg} days z<-{THRESHOLD}")

    def ols_simple(df):
        if len(df) < 5:
            return None, None, None, None
        X   = sm.add_constant(df['signal'])
        res = sm.OLS(df['ret_t1'], X).fit(
            cov_type='HAC', cov_kwds={'maxlags': min(2, len(df)-2)})
        return (res.params['signal'], res.tvalues['signal'],
                res.pvalues['signal'], res.rsquared)

    b_pos, t_pos, p_pos, r2_pos = ols_simple(df_pos)
    b_neg, t_neg, p_neg, r2_neg = ols_simple(df_neg)

    m_pos_t1 = df_pos['ret_t1'].mean() if n_pos > 0 else np.nan
    m_neg_t1 = df_neg['ret_t1'].mean() if n_neg > 0 else np.nan

    def fmt(b, t, p):
        if b is None:
            return "N/A (n<5)"
        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
        return f"β={b:+.5f} (t={t:+.2f}, p={p:.3f}{sig})"

    print(f"    Positive tail (z>+{THRESHOLD}): {fmt(b_pos, t_pos, p_pos)}")
    print(f"    Negative tail (z<-{THRESHOLD}): {fmt(b_neg, t_neg, p_neg)}")

    asym_results.append({
        'Asset':    asset,
        'n_pos':    n_pos,
        'β_pos':    round(b_pos, 5) if b_pos is not None else None,
        'p_pos':    round(p_pos, 3) if p_pos is not None else None,
        'μt+1_pos': round(m_pos_t1, 5) if not np.isnan(m_pos_t1 or np.nan) else None,
        'n_neg':    n_neg,
        'β_neg':    round(b_neg, 5) if b_neg is not None else None,
        'p_neg':    round(p_neg, 3) if p_neg is not None else None,
        'μt+1_neg': round(m_neg_t1, 5) if not np.isnan(m_neg_t1 or np.nan) else None,
    })

    colors_pn = ['#27ae60', '#e74c3c']

    ax_pos = axes[0, idx]
    if n_pos > 0:
        ax_pos.scatter(df_pos['signal'], df_pos['ret_t1'],
                       color=colors_pn[0], alpha=0.6, s=40, zorder=3)
        if b_pos is not None:
            x_r = np.linspace(df_pos['signal'].min(), df_pos['signal'].max(), 50)
            ax_pos.plot(x_r,
                        sm.OLS(df_pos['ret_t1'],
                               sm.add_constant(df_pos['signal'])).fit().predict(
                            sm.add_constant(x_r)), 'k-', lw=2)
    ax_pos.axhline(0, color='gray', lw=0.6, ls='--', alpha=0.5)
    ax_pos.axvline(THRESHOLD, color='green', lw=0.8, ls=':', alpha=0.6)
    c_pos = 'green' if (p_pos or 1) < 0.10 else 'gray'
    t_pos_str = fmt(b_pos, t_pos, p_pos) if b_pos is not None else "N/A (n<5)"
    ax_pos.set_title(f'{asset} — Positive tail (n={n_pos})\n{t_pos_str}',
                     fontsize=8.5, color=c_pos)
    ax_pos.set_xlabel('Signal (t)')
    ax_pos.set_ylabel('Return t+1' if idx == 0 else '')

    ax_neg = axes[1, idx]
    if n_neg > 0:
        ax_neg.scatter(df_neg['signal'], df_neg['ret_t1'],
                       color=colors_pn[1], alpha=0.6, s=40, zorder=3)
        if b_neg is not None:
            x_r = np.linspace(df_neg['signal'].min(), df_neg['signal'].max(), 50)
            ax_neg.plot(x_r,
                        sm.OLS(df_neg['ret_t1'],
                               sm.add_constant(df_neg['signal'])).fit().predict(
                            sm.add_constant(x_r)), 'k-', lw=2)
    ax_neg.axhline(0, color='gray', lw=0.6, ls='--', alpha=0.5)
    ax_neg.axvline(-THRESHOLD, color='red', lw=0.8, ls=':', alpha=0.6)
    c_neg = 'green' if (p_neg or 1) < 0.10 else 'gray'
    t_neg_str = fmt(b_neg, t_neg, p_neg) if b_neg is not None else "N/A (n<5)"
    ax_neg.set_title(f'{asset} — Negative tail (n={n_neg})\n{t_neg_str}',
                     fontsize=8.5, color=c_neg)
    ax_neg.set_xlabel('Signal (t)')
    ax_neg.set_ylabel('Return t+1' if idx == 0 else '')

fig.suptitle(f'[S9] Tail asymmetry — Positive tail (green) vs Negative tail (red)\n'
             f'Threshold |z| = {THRESHOLD} | Black line = OLS regression',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/S9_asymetrie_queues.png', dpi=300)
plt.show()
plt.close()

df_asym = pd.DataFrame(asym_results)
df_asym.to_csv(f'{OUTPUTS_PATH}/tests/S9_asymetrie_queues.csv', index=False)
results_summary['S9_Asym'] = df_asym
print("  → Figure: S9_asymetrie_queues.png")

# =============================================================================
# [S10] POOLED BINOMIAL TEST — All assets / positive and negative tails
# =============================================================================
print("\n" + "=" * 65)
print(f"[S10] POOLED BINOMIAL TEST + ASYMMETRY — All assets combined")
print("=" * 65)

all_correct_pos, all_correct_neg, all_correct_all = [], [], []
n_tot_pos, n_tot_neg, n_tot_all = 0, 0, 0
asym_counts = []

for asset in ASSETS:
    sig_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['signal_final'])
    ret_s = (panel_data[panel_data['entreprise'] == asset]
             .set_index('trading_date')['log_return'])

    df_b = pd.DataFrame({'ret_t1': ret_s.shift(-1),
                          'signal': sig_s}).dropna()

    df_p = df_b[df_b['signal'] >  THRESHOLD]
    n_p  = len(df_p)
    k_p  = int(((df_p['signal'] > 0) & (df_p['ret_t1'] > 0)).sum()) if n_p > 0 else 0

    df_n = df_b[df_b['signal'] < -THRESHOLD]
    n_n  = len(df_n)
    k_n  = int(((df_n['signal'] < 0) & (df_n['ret_t1'] < 0)).sum()) if n_n > 0 else 0

    df_t = df_b[df_b['signal'].abs() > THRESHOLD]
    n_t  = len(df_t)
    k_t  = int((((df_t['signal'] > 0) & (df_t['ret_t1'] > 0)) |
                ((df_t['signal'] < 0) & (df_t['ret_t1'] < 0))).sum()) if n_t > 0 else 0

    n_tot_pos += n_p; all_correct_pos.append(k_p)
    n_tot_neg += n_n; all_correct_neg.append(k_n)
    n_tot_all += n_t; all_correct_all.append(k_t)

    print(f"  {asset:10s}: pos n={n_p:2d} k={k_p:2d} | "
          f"neg n={n_n:2d} k={k_n:2d} | total n={n_t:2d} k={k_t:2d}")
    asym_counts.append({'Asset': asset,
                         'n_pos': n_p, 'k_pos': k_p,
                         'rate_pos': round(k_p/n_p, 3) if n_p > 0 else None,
                         'n_neg': n_n, 'k_neg': k_n,
                         'rate_neg': round(k_n/n_n, 3) if n_n > 0 else None})

k_tot_pos = sum(all_correct_pos)
k_tot_neg = sum(all_correct_neg)
k_tot_all = sum(all_correct_all)

def binom_pooled(k, n, label):
    if n < 5:
        print(f"  {label:40s}: N insufficient ({n})")
        return None, None
    res = stats.binomtest(k, n, p=0.5, alternative='greater')
    sig = "***" if res.pvalue < 0.01 else "**" if res.pvalue < 0.05 else "*" if res.pvalue < 0.10 else ""
    print(f"  {label:40s}: {k}/{n} ({k/n:.1%}) | p={res.pvalue:.3f}{sig}")
    return k/n, res.pvalue

print(f"\n  --- Pooled results (all assets) ---")
rate_pos, p_pos_pool = binom_pooled(k_tot_pos, n_tot_pos,
                                     f"Positive tails (z>+{THRESHOLD})")
rate_neg, p_neg_pool = binom_pooled(k_tot_neg, n_tot_neg,
                                     f"Negative tails (z<-{THRESHOLD})")
rate_all, p_all_pool = binom_pooled(k_tot_all, n_tot_all,
                                     f"All tails (|z|>{THRESHOLD})")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 6))

x_a   = np.arange(len(ASSETS))
width = 0.35
ax1.bar(x_a - width/2,
        [d['n_pos'] for d in asym_counts],
        width, label=f'z>+{THRESHOLD}', color='#27ae60', alpha=0.8)
ax1.bar(x_a + width/2,
        [d['n_neg'] for d in asym_counts],
        width, label=f'z<-{THRESHOLD}', color='#e74c3c', alpha=0.8)
ax1.set_xticks(x_a)
ax1.set_xticklabels(ASSETS, rotation=15)
ax1.set_ylabel('Number of tactical days')
ax1.set_title('Tactical days distribution\nby asset and signal sign')
ax1.legend()

rate_pos_list = [d['rate_pos'] if d['rate_pos'] is not None else 0
                  for d in asym_counts]
rate_neg_list = [d['rate_neg'] if d['rate_neg'] is not None else 0
                  for d in asym_counts]
ax2.bar(x_a - width/2, rate_pos_list, width,
        label=f'z>+{THRESHOLD}', color='#27ae60', alpha=0.8)
ax2.bar(x_a + width/2, rate_neg_list, width,
        label=f'z<-{THRESHOLD}', color='#e74c3c', alpha=0.8)
ax2.axhline(0.5, color='black', lw=1.5, ls='--', alpha=0.7, label='50% (random)')
ax2.set_xticks(x_a)
ax2.set_xticklabels(ASSETS, rotation=15)
ax2.set_ylabel('Correct prediction rate')
ax2.set_ylim(0, 1)
ax2.set_title('Directional accuracy\nby asset and tail sign')
ax2.legend(fontsize=9)

labels_pool = [f'Positive tail\n(n={n_tot_pos})',
               f'Negative tail\n(n={n_tot_neg})',
               f'All tails\n(n={n_tot_all})']
rates_pool  = [rate_pos or 0, rate_neg or 0, rate_all or 0]
pvals_pool  = [p_pos_pool or 1, p_neg_pool or 1, p_all_pool or 1]
colors_pool = ['#27ae60', '#e74c3c', '#4575b4']

bars = ax3.bar(labels_pool, rates_pool, color=colors_pool, alpha=0.8,
               edgecolor='white')
ax3.axhline(0.5, color='black', lw=1.5, ls='--', alpha=0.7, label='50% (random)')
for bar, p in zip(bars, pvals_pool):
    sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    if sig:
        ax3.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.02, sig,
                 ha='center', fontsize=14, color='black')
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() / 2,
             f'p={p:.3f}',
             ha='center', va='center', fontsize=9, color='white',
             fontweight='bold')
ax3.set_ylabel('Correct prediction rate')
ax3.set_ylim(0, 0.9)
ax3.set_title('Pooled binomial test\n(all assets combined)')
ax3.legend()

fig.suptitle(f'[S10] Pooled binomial test + Tail asymmetry\n'
             f'Positive tails (green) vs negative tails (red) — threshold |z|={THRESHOLD}',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUTS_PATH}/tests/S10_binomial_poole.png', dpi=300)
plt.show()
plt.close()

df_pool = pd.DataFrame([
    {'Test': f'Pooled positive tail (z>+{THRESHOLD})',
     'N': n_tot_pos, 'k': k_tot_pos,
     'Rate': round(rate_pos or 0, 3), 'p_binom': round(p_pos_pool or 1, 3)},
    {'Test': f'Pooled negative tail (z<-{THRESHOLD})',
     'N': n_tot_neg, 'k': k_tot_neg,
     'Rate': round(rate_neg or 0, 3), 'p_binom': round(p_neg_pool or 1, 3)},
    {'Test': f'All pooled tails (|z|>{THRESHOLD})',
     'N': n_tot_all, 'k': k_tot_all,
     'Rate': round(rate_all or 0, 3), 'p_binom': round(p_all_pool or 1, 3)},
])
df_pool.to_csv(f'{OUTPUTS_PATH}/tests/S10_binomial_poole.csv', index=False)
results_summary['S10_Pool'] = df_pool
print("  → Figure: S10_binomial_poole.png")

# =============================================================================
# SUMMARY EXPORT
# =============================================================================
print("\n" + "=" * 65)
print("SUMMARY EXPORT")
print("=" * 65)

with open(f'{OUTPUTS_PATH}/tests/synthese_tests.txt', 'w') as f:
    f.write("ECONOMETRIC TESTS — SUMMARY\n")
    f.write("=" * 65 + "\n\n")
    for key, df in results_summary.items():
        f.write(f"[{key}]\n")
        f.write(df.to_string(index=False))
        f.write("\n\n")
    f.write("Legend: *** p<0.01 | ** p<0.05 | * p<0.10\n")

print("\n✓ All figures saved in outputs/tests/")
print("✓ All tests completed.")