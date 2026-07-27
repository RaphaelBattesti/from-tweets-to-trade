# --- Repo-relative paths: every path below is resolved from the repository root,
# --- so the script runs identically on any machine. See README.md > Reproducing.
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns

print("Loading local data...")
mcaps = pd.read_csv("data/raw/market_caps_monthly.csv")
prices_daily = pd.read_csv("data/raw/prices_yahoo_python.csv")
# 1. Clean and prepare returns
prices_daily['Date'] = pd.to_datetime(prices_daily['Date'])
prices_daily.set_index('Date', inplace=True)

# Forward fill missing values (holidays) to align all series
prices_daily.ffill(inplace=True)
returns = prices_daily.pct_change().dropna()

# Mapping to link names from the mcaps CSV to their tickers
tickers_map = {
    'Adidas': 'ADS.DE',
    'BASF': 'BAS.DE',
    'CRH': 'CRH',
    'Daimler': 'DTG.DE',
    'Philips': 'PHIA.AS'
}

print("Downloading benchmark index (Euro Stoxx 50)...")
benchmark = yf.download("^STOXX50E", start=returns.index.min(), end=returns.index.max(), progress=False)['Close']

if isinstance(benchmark, pd.DataFrame):
    benchmark = benchmark.iloc[:, 0]

bench_returns = benchmark.pct_change().dropna()

# Align returns for covariance calculation
aligned_returns = pd.concat([returns, bench_returns.rename('Market')], axis=1).dropna()

stats_list = []

print("Retrieving sectors and calculating Betas...\n")
for name, ticker in tickers_map.items():
    # Sector info via yfinance
    try:
        info = yf.Ticker(ticker).info
        sector = info.get('sector', 'Unknown')
    except Exception:
        sector = 'Unknown'

    # Historical Beta calculation (Covariance(Asset, Market) / Variance(Market))
    cov_matrix = np.cov(aligned_returns[ticker], aligned_returns['Market'])
    beta = cov_matrix[0, 1] / cov_matrix[1, 1]

    # Average Market Cap (converted to billions)
    avg_mcap = mcaps[name].mean() / 1e9

    stats_list.append({
        'Asset': name,
        'Ticker': ticker,
        'Sector': sector,
        'Avg. Market Cap (€ Billions)': round(avg_mcap, 2),
        'Historical Beta (vs STOXX50E)': round(beta, 2)
    })

df_stats = pd.DataFrame(stats_list)
corr_matrix = returns.corr().round(3)

# Final console output
print("=== INVESTMENT UNIVERSE SYNTHESIS ===")
print(df_stats.to_string(index=False))

print("\n=== CORRELATION MATRIX ===")
print(corr_matrix.to_string())

# =============================================================================
# CHART GENERATION
# =============================================================================
print("\nGenerating charts...")

# Global style configuration
sns.set_theme(style="whitegrid")

# 1. Market Cap Bar Chart
plt.figure(figsize=(10, 6))
sns.barplot(x='Asset', y='Avg. Market Cap (€ Billions)', data=df_stats, palette='viridis', hue='Asset', legend=False)
plt.title('Average Market Capitalization by Asset (2022-2023)', fontsize=14, fontweight='bold')
plt.ylabel("Billions of Euros (€)", fontsize=12)
plt.xlabel("Company", fontsize=12)
plt.tight_layout()
plt.savefig('outputs/figures/UNIVERSE_market_caps_EN.png', dpi=300)
plt.close()

# 2. Beta Bar Chart
plt.figure(figsize=(10, 6))
sns.barplot(x='Asset', y='Historical Beta (vs STOXX50E)', data=df_stats, palette='coolwarm', hue='Asset', legend=False)
plt.axhline(1.0, color='red', linestyle='--', linewidth=2, label='Market (Beta = 1.0)')
plt.title("Risk Profile: Historical Beta vs Euro Stoxx 50", fontsize=14, fontweight='bold')
plt.ylabel("Beta", fontsize=12)
plt.xlabel("Company", fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig('outputs/figures/UNIVERSE_betas_EN.png', dpi=300)
plt.close()

# 3. Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='RdYlGn', vmin=0, vmax=1,
            linewidths=0.5, annot_kws={"size": 11, "weight": "bold"})
plt.title("Daily Returns Correlation Matrix", fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('outputs/figures/UNIVERSE_correlation_heatmap_EN.png', dpi=300)
plt.close()

print("✅ Charts successfully saved in the current directory:")
print("  - UNIVERSE_market_caps_EN.png")
print("  - UNIVERSE_betas_EN.png")
print("  - UNIVERSE_correlation_heatmap_EN.png")