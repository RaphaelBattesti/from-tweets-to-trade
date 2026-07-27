"""
sensitivity_kappa_threshold.py
==============================
Robustness analysis — Sensitivity to κ (shrinkage) and tactical threshold.

Parameters tested:
  - κ (kappa)                  : shrinkage of FinBERT score toward historical prior
  - TACTICAL_SIGNAL_THRESHOLD  : threshold |z-score| triggering tactical rebalancing

Parameter NOT varied:
  - MAX_TWEETS_DAY = 30        : anchored to actual scraping capacity (15 tweets × 2 keywords)
                                 Varying it would misrepresent the model's own constraint.

Outputs (prefix KAPPA_SENS_ to avoid overwriting):
  - KAPPA_SENS_grid.csv          : full grid (κ × threshold × metrics + Z-score stats)
  - KAPPA_SENS_heatmap_sharpe.png: Sharpe ratio heatmap (κ in rows, threshold in columns)
  - KAPPA_SENS_heatmap_trades.png: tactical trade count heatmap
  - KAPPA_SENS_table.png         : formatted table for thesis integration

Usage:
  python sensitivity_kappa_threshold.py
"""

# --- Repo-relative paths: every path below is resolved from the repository root,
# --- so the script runs identically on any machine. See README.md > Reproducing.
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

import os
import warnings
import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import yfinance as yf

from pypfopt import black_litterman
from pypfopt.efficient_frontier import EfficientFrontier
from pypfopt.black_litterman import BlackLittermanModel
from pypfopt import objective_functions
from sklearn.covariance import LedoitWolf

from statsmodels.tsa.stattools import adfuller
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# =============================================================================
# 0. PATHS AND PARAMETER GRID
# =============================================================================

RAW_SCORED_CSV  = 'data/processed/6_tweets_scored_master_FinBERT.csv'
PRICES_CSV      = 'data/raw/prices_yahoo_python.csv'
MCAPS_CSV       = 'data/raw/market_caps_monthly.csv'
OUTPUT_DIR      = 'outputs/sensitivity'

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Parameter grid
KAPPA_GRID      = [2, 3, 5, 7, 10]
THRESHOLD_GRID  = [1.0, 1.2, 1.5, 2.0, 2.5]

# Fixed parameters (identical to main backtest)
START_DATE              = '2022-01-01'
END_DATE                = '2023-12-31'
PRE_PERIOD_START        = '2021-06-01'
TRADING_DAYS_YEAR       = 252
TRANSACTION_COST        = 0.001
WEIGHT_TOLERANCE_BL     = 0.10
WEIGHT_TOLERANCE_PRIOR  = 0.05
RF_RATE                 = 0.0204
ESTIMATION_WINDOW       = 63
REBAL_FREQUENCY         = 21
MAX_TWEETS_DAY          = 30   # FIXED — actual scraping capacity

Z_WINDOW                = 21
SMA_WINDOW              = 3

ASSETS = ['Adidas', 'BASF', 'Daimler', 'CRH', 'Philips']

TICKERS_MAP = {
    'Adidas':  'ADS.DE',
    'BASF':    'BAS.DE',
    'Daimler': 'DTG.DE',
    'CRH':     'CRH',
    'Philips': 'PHIA.AS'
}

TICKERS_MAP_PRE = {
    'Adidas':  'ADS.DE',
    'BASF':    'BAS.DE',
    'Daimler': 'MBG.DE',
    'CRH':     'CRH',
    'Philips': 'PHIA.AS'
}

# =============================================================================
# 1. SIGNAL PIPELINE (Score_continu)
# =============================================================================

def compute_signal(df_raw: pd.DataFrame, kappa: float) -> pd.DataFrame:
    df = df_raw.copy()
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['trading_date'] = pd.to_datetime(df['datetime'].dt.date)
    df.loc[df['day_of_week'] == 5, 'trading_date'] += pd.Timedelta(days=2)
    df.loc[df['day_of_week'] == 6, 'trading_date'] += pd.Timedelta(days=1)

    daily_stats = df.groupby(['entreprise', 'trading_date']).agg(
        n_tweets=('polarity_score', 'count'),
        raw_score=('polarity_score', 'mean')
    ).reset_index()

    daily_stats = daily_stats.sort_values(['entreprise', 'trading_date'])
    daily_stats['prior_mean'] = daily_stats.groupby('entreprise')['raw_score'].transform(
        lambda x: x.expanding().mean().shift(1)
    ).fillna(0.0)

    n = daily_stats['n_tweets']
    daily_stats['shrunk_score'] = (
        (n / (n + kappa)) * daily_stats['raw_score'] +
        (kappa / (n + kappa)) * daily_stats['prior_mean']
    )

    dates_ouvre = pd.bdate_range(start=START_DATE, end=END_DATE)
    calendriers = []
    for entreprise in ASSETS:
        df_cal = pd.DataFrame({'trading_date': dates_ouvre, 'entreprise': entreprise})
        calendriers.append(df_cal)
    df_cal_complet = pd.concat(calendriers, ignore_index=True)
    df_cal_complet['trading_date'] = pd.to_datetime(df_cal_complet['trading_date'])
    daily_stats['trading_date'] = pd.to_datetime(daily_stats['trading_date'])

    daily_stats = pd.merge(df_cal_complet, daily_stats,
                           on=['entreprise', 'trading_date'], how='left')
    daily_stats = daily_stats.sort_values(['entreprise', 'trading_date'])
    daily_stats['n_tweets'] = daily_stats['n_tweets'].fillna(0)

    daily_stats['shrunk_score'] = daily_stats.groupby('entreprise')['shrunk_score'].transform(
        lambda x: x.ffill()
    ).fillna(0.0)

    daily_stats['z_score'] = daily_stats.groupby('entreprise')['shrunk_score'].transform(
        lambda x: (x - x.rolling(Z_WINDOW, min_periods=10).mean()) /
                  (x.rolling(Z_WINDOW, min_periods=10).std() + 1e-8)
    )

    daily_stats['signal_final'] = daily_stats.groupby('entreprise')['z_score'].transform(
        lambda x: x.rolling(SMA_WINDOW, min_periods=1).mean()
    ).fillna(0.0)

    return daily_stats[['trading_date', 'entreprise', 'n_tweets', 'z_score', 'signal_final']]


# =============================================================================
# 2. BACKTEST PIPELINE (ABL_execution)
# =============================================================================

def ledoit_wolf_cov(returns_window: pd.DataFrame) -> pd.DataFrame:
    lw = LedoitWolf().fit(returns_window.values)
    return pd.DataFrame(
        lw.covariance_ * TRADING_DAYS_YEAR,
        index=returns_window.columns,
        columns=returns_window.columns
    )


def compute_rolling_estimates(ret_window, mkt_prices_window, mcaps_dict):
    cov   = ledoit_wolf_cov(ret_window)
    vol   = ret_window.std() * np.sqrt(TRADING_DAYS_YEAR)
    if len(mkt_prices_window) >= 5:
        delta = black_litterman.market_implied_risk_aversion(
            mkt_prices_window, frequency=TRADING_DAYS_YEAR, risk_free_rate=RF_RATE)
        delta = float(np.clip(delta, 1.0, 10.0))
    else:
        delta = 2.5
    pi = black_litterman.market_implied_prior_returns(mcaps_dict, delta, cov)
    return cov, vol, delta, pi


def get_mcaps_for_date(date, mcaps_df):
    available = mcaps_df[mcaps_df['date'] <= date]
    if available.empty:
        available = mcaps_df.iloc[[0]]
    return {asset: float(available.iloc[-1][asset]) for asset in ASSETS}


def calculate_metrics(returns, trades=0):
    ann_return   = (1 + returns).prod() ** (TRADING_DAYS_YEAR / len(returns)) - 1
    ann_vol      = returns.std() * np.sqrt(TRADING_DAYS_YEAR)
    sharpe       = (ann_return - RF_RATE) / ann_vol if ann_vol > 0 else 0.0
    downside_vol = returns[returns < 0].std() * np.sqrt(TRADING_DAYS_YEAR)
    sortino      = (ann_return - RF_RATE) / downside_vol if downside_vol > 0 else 0.0
    cum_ret      = (1 + returns).cumprod()
    max_dd       = ((cum_ret - cum_ret.cummax()) / cum_ret.cummax()).min()
    return {'Ann. Return': ann_return, 'Ann. Volatility': ann_vol,
            'Sharpe': sharpe, 'Sortino': sortino,
            'Max Drawdown': max_dd, 'N Tactical Trades': trades}


def compute_objective_metrics(signal_series):
    clean_series = signal_series.dropna()
    if len(clean_series) < 30:
        return {"ADF": np.nan, "Hurst": np.nan, "HalfLife": np.nan}

    adf_stat = adfuller(clean_series)[0]

    lags = range(2, 20)
    tau = [np.sqrt(np.std(np.subtract(clean_series[lag:].values, clean_series[:-lag].values))) for lag in lags]
    h_exp = np.polyfit(np.log(lags), np.log(tau), 1) * 2.0

    y = clean_series.diff().dropna()
    x = sm.add_constant(clean_series.shift(1).dropna())
    model = sm.OLS(y, x).fit()
    half_life = -np.log(2) / model.params.iloc[1] if model.params.iloc[1] < 0 else np.nan

    return {"ADF": adf_stat, "Hurst": h_exp, "HalfLife": half_life}


def run_backtest(signal_df: pd.DataFrame,
                 threshold: float,
                 preloaded: dict) -> dict:
    returns_df     = preloaded['returns_df']
    simple_returns = preloaded['simple_returns']
    market_prices  = preloaded['market_prices_full']
    mcaps_monthly  = preloaded['mcaps_monthly']
    pre_window     = preloaded['pre_window']
    mkt_pre_window = preloaded['mkt_pre_window']
    w_prior_init   = preloaded['w_prior_initial']
    cov_init       = preloaded['cov_init']
    vol_init       = preloaded['vol_init']
    pi_init        = preloaded['pi_init']

    valid_dates = (returns_df.index.to_frame(name='trading_date')
                   .reset_index(drop=True)
                   .assign(next_valid_date=lambda df: df['trading_date']))

    signal_aligned = pd.merge_asof(
        signal_df.sort_values('trading_date'),
        valid_dates.rename(columns={'trading_date': 'trading_date'}),
        on='trading_date', direction='forward'
    )

    sentiment_agg = (signal_aligned
                     .groupby(['entreprise', 'next_valid_date'])
                     .agg(signal_final=('signal_final', 'mean'),
                          n_tweets=('n_tweets', 'sum'))
                     .reset_index()
                     .rename(columns={'next_valid_date': 'trading_date'}))

    sentiment_agg['signal_final'] = (
        sentiment_agg.groupby('entreprise')['signal_final']
        .transform(lambda x: x.ewm(span=3, adjust=False).mean())
    )
    sentiment_agg['n_tweets'] = (
        sentiment_agg.groupby('entreprise')['n_tweets']
        .transform(lambda x: x.rolling(window=3, min_periods=1).mean())
    )

    prices_raw = preloaded['prices_raw']
    panel_data = pd.merge(
        prices_raw[prices_raw['trading_date'].between(START_DATE, END_DATE)],
        sentiment_agg,
        on=['entreprise', 'trading_date'],
        how='inner'
    )

    dates = returns_df.index

    portfolio_bl_val   = 100.0
    current_bl_weights = w_prior_init.copy()

    cov_current = cov_init.copy()
    vol_current = vol_init.copy()
    pi_current  = pi_init.copy()

    val_history_bl      = []
    trades_count_bl     = 0
    trades_tactical_bl  = 0

    for i, date in enumerate(dates):
        daily_ret    = simple_returns.loc[date].values
        ret_bl_day   = float(np.dot(current_bl_weights, daily_ret))

        portfolio_bl_val   *= (1 + ret_bl_day)
        current_bl_weights  = current_bl_weights * (1 + daily_ret) / (1 + ret_bl_day)

        is_monthly_rebal = (i % REBAL_FREQUENCY == 0)

        if is_monthly_rebal:
            if i == 0:
                rolling_ret = pre_window
                mkt_window  = mkt_pre_window
            else:
                start_idx   = max(0, i - ESTIMATION_WINDOW)
                rolling_ret = returns_df.iloc[start_idx:i]
                start_date_w = dates[start_idx]
                mkt_window   = market_prices[
                    (market_prices.index >= start_date_w) &
                    (market_prices.index < date)
                ]
            mcaps_current = get_mcaps_for_date(date, mcaps_monthly)
            cov_current, vol_current, _, pi_current = compute_rolling_estimates(
                rolling_ret, mkt_window, mcaps_current
            )

        daily_sentiment  = panel_data[panel_data['trading_date'] == date].set_index('entreprise')
        max_signal_today = (daily_sentiment['signal_final'].abs().max()
                            if not daily_sentiment.empty else 0.0)
        is_tactical = (not daily_sentiment.empty) and (max_signal_today > threshold)

        if is_monthly_rebal or is_tactical:
            views_dict       = {}
            confidences_list = []

            for asset in ASSETS:
                if asset in daily_sentiment.index:
                    s_score  = float(daily_sentiment.loc[asset, 'signal_final'])
                    n_tweets = float(daily_sentiment.loc[asset, 'n_tweets'])
                    views_dict[asset] = float(pi_current[asset]) + (
                        s_score * float(vol_current[asset]) * 0.1
                    )
                    confidence = (min((n_tweets / MAX_TWEETS_DAY) * 0.90, 0.95)
                                  if n_tweets > 0 and not pd.isna(n_tweets) else 0.01)
                    confidences_list.append(confidence)
                else:
                    views_dict[asset] = float(pi_current[asset])
                    confidences_list.append(0.01)

            try:
                bl_model = BlackLittermanModel(
                    cov_current, pi=pi_current,
                    absolute_views=views_dict,
                    omega="idzorek",
                    view_confidences=confidences_list,
                    tau=0.05
                )
                ef_post = EfficientFrontier(bl_model.bl_returns(), bl_model.bl_cov())
                ef_post.add_objective(objective_functions.L2_reg, gamma=0.5)
                target_dict_bl    = ef_post.max_sharpe(risk_free_rate=RF_RATE)
                target_weights_bl = np.array([target_dict_bl.get(col, 0) for col in ASSETS])

                if np.max(np.abs(target_weights_bl - current_bl_weights)) > WEIGHT_TOLERANCE_BL:
                    turnover_today_bl  = float(np.sum(np.abs(target_weights_bl - current_bl_weights)))
                    portfolio_bl_val  -= turnover_today_bl * TRANSACTION_COST * portfolio_bl_val
                    current_bl_weights = target_weights_bl.copy()
                    trades_count_bl   += 1
                    if is_tactical and not is_monthly_rebal:
                        trades_tactical_bl += 1
            except Exception:
                pass

        val_history_bl.append(portfolio_bl_val)

    pf_series = pd.Series(val_history_bl, index=dates)
    rets      = pf_series.pct_change().dropna()
    metrics   = calculate_metrics(rets, trades=trades_count_bl)
    metrics['N Tactical Trades'] = trades_tactical_bl
    return metrics


# =============================================================================
# 3. DATA LOADING
# =============================================================================

def load_all_data() -> dict:
    print("=" * 60)
    print("LOADING DATA (once)")
    print("=" * 60)

    prices_raw = pd.read_csv(PRICES_CSV)
    prices_raw['trading_date'] = pd.to_datetime(prices_raw['trading_date'])
    prices_raw = prices_raw[prices_raw['entreprise'].isin(ASSETS)]

    returns_df = (prices_raw[prices_raw['trading_date'].between(START_DATE, END_DATE)]
                  .pivot(index='trading_date', columns='entreprise', values='log_return')
                  .dropna()
                  .reindex(columns=ASSETS))
    simple_returns = np.exp(returns_df) - 1

    mcaps_monthly = pd.read_csv(MCAPS_CSV)
    mcaps_monthly['date'] = pd.to_datetime(mcaps_monthly['date'])

    print("  Downloading Euro Stoxx 50...")
    market_prices_full = yf.download(
        "^STOXX50E", start=PRE_PERIOD_START, end=END_DATE,
        progress=False, auto_adjust=True
    )["Close"]
    if isinstance(market_prices_full, pd.DataFrame):
        market_prices_full = market_prices_full.iloc[:, 0]
    market_prices_full = market_prices_full.dropna()

    print("  Downloading pre-period prices (Daimler proxy = MBG.DE)...")
    pre_prices_dict = {}
    for name, ticker_str in TICKERS_MAP_PRE.items():
        hist = yf.download(
            ticker_str, start=PRE_PERIOD_START, end=START_DATE,
            progress=False, auto_adjust=True
        )['Close']
        if isinstance(hist, pd.DataFrame):
            hist = hist.iloc[:, 0]
        pre_prices_dict[name] = hist.dropna()

    pre_prices_df  = pd.DataFrame(pre_prices_dict).ffill().dropna()
    pre_returns    = np.log(pre_prices_df / pre_prices_df.shift(1)).dropna()
    pre_returns    = pre_returns.reindex(columns=ASSETS)
    pre_window     = pre_returns.tail(ESTIMATION_WINDOW)

    mkt_pre_window = market_prices_full[
        market_prices_full.index < pd.Timestamp(START_DATE)
    ].tail(ESTIMATION_WINDOW)

    mcaps_initial = get_mcaps_for_date(pd.Timestamp(START_DATE), mcaps_monthly)
    cov_init, vol_init, delta_init, pi_init = compute_rolling_estimates(
        pre_window, mkt_pre_window, mcaps_initial
    )
    print(f"  Initial δ: {delta_init:.4f}")

    ef_init = EfficientFrontier(pi_init, cov_init)
    ef_init.add_objective(objective_functions.L2_reg, gamma=0.5)
    w_init_dict     = ef_init.max_sharpe(risk_free_rate=RF_RATE)
    w_prior_initial = np.array([w_init_dict.get(col, 0) for col in ASSETS])

    print("  ✅ Data loaded.\n")

    return {
        'prices_raw':         prices_raw,
        'returns_df':         returns_df,
        'simple_returns':     simple_returns,
        'market_prices_full': market_prices_full,
        'mcaps_monthly':      mcaps_monthly,
        'pre_window':         pre_window,
        'mkt_pre_window':     mkt_pre_window,
        'w_prior_initial':    w_prior_initial,
        'cov_init':           cov_init,
        'vol_init':           vol_init,
        'pi_init':            pi_init,
    }


# =============================================================================
# 4. RAW TWEET LOADING
# =============================================================================

def load_raw_tweets() -> pd.DataFrame:
    print("  Loading raw scored tweets...")
    df = pd.read_csv(RAW_SCORED_CSV, on_bad_lines='skip', low_memory=False)

    df['date_clean'] = df['date'].astype(str).str[:30]
    df['datetime']   = pd.to_datetime(
        df['date_clean'], format='%a %b %d %H:%M:%S %z %Y', errors='coerce'
    )
    df = df.dropna(subset=['datetime']).copy()
    df = df[df['datetime'] >= pd.Timestamp('2022-01-01', tz='UTC')]

    print(f"  ✅ {len(df):,} tweets loaded.\n")
    return df


# =============================================================================
# 5. PLOT FUNCTIONS — ALL LABELS IN ENGLISH
# =============================================================================

def plot_heatmap_sharpe(grid_df: pd.DataFrame):
    pivot    = grid_df.pivot(index='kappa', columns='threshold', values='Sharpe')
    baseline = (pivot.loc[5, 1.5]
                if (5 in pivot.index and 1.5 in pivot.columns)
                else pivot.values.mean())

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor('white')

    sns.heatmap(
        pivot,
        annot=True, fmt='.3f',
        cmap='RdYlGn',
        center=baseline,
        linewidths=0.5,
        ax=ax,
        annot_kws={'size': 11, 'weight': 'bold'}
    )

    # Highlight baseline cell
    if 5 in pivot.index and 1.5 in pivot.columns:
        row_idx = list(pivot.index).index(5)
        col_idx = list(pivot.columns).index(1.5)
        ax.add_patch(plt.Rectangle(
            (col_idx, row_idx), 1, 1,
            fill=False, edgecolor='black', lw=3, clip_on=False
        ))

    ax.set_title(
        'Sensitivity Analysis — BL-Twitter Sharpe Ratio\n'
        'κ (shrinkage) × Tactical threshold |z-score|  |  Jan 2022 – Dec 2023',
        fontsize=12, fontweight='bold', pad=15
    )
    ax.set_xlabel('Tactical threshold |z-score|', fontsize=11)
    ax.set_ylabel('κ (shrinkage)', fontsize=11)
    ax.tick_params(axis='both', labelsize=10)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, 'KAPPA_SENS_heatmap_sharpe.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ Saved: {out_path}")


def plot_heatmap_trades(grid_df: pd.DataFrame):
    pivot = grid_df.pivot(index='kappa', columns='threshold', values='N Tactical Trades')

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor('white')

    sns.heatmap(
        pivot,
        annot=True, fmt='.0f',
        cmap='Blues_r',
        linewidths=0.5,
        ax=ax,
        annot_kws={'size': 11}
    )

    if 5 in pivot.index and 1.5 in pivot.columns:
        row_idx = list(pivot.index).index(5)
        col_idx = list(pivot.columns).index(1.5)
        ax.add_patch(plt.Rectangle(
            (col_idx, row_idx), 1, 1,
            fill=False, edgecolor='black', lw=3, clip_on=False
        ))

    ax.set_title(
        'Sensitivity Analysis — Number of Tactical Trades\n'
        'κ (shrinkage) × Tactical threshold |z-score|  |  Jan 2022 – Dec 2023',
        fontsize=12, fontweight='bold', pad=15
    )
    ax.set_xlabel('Tactical threshold |z-score|', fontsize=11)
    ax.set_ylabel('κ (shrinkage)', fontsize=11)
    ax.tick_params(axis='both', labelsize=10)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, 'KAPPA_SENS_heatmap_trades.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ Saved: {out_path}")


def plot_summary_table(grid_df: pd.DataFrame):
    display_df = grid_df.copy()

    display_df['κ']          = display_df['kappa']
    display_df['Threshold']  = display_df['threshold']
    display_df['Sharpe']     = display_df['Sharpe'].map('{:.3f}'.format)
    display_df['Ann. Ret.']  = display_df['Ann. Return'].map('{:.2%}'.format)
    display_df['Ann. Vol.']  = display_df['Ann. Volatility'].map('{:.2%}'.format)
    display_df['Max DD']     = display_df['Max Drawdown'].map('{:.2%}'.format)
    display_df['Trades']     = display_df['N Tactical Trades'].map('{:.0f}'.format)
    display_df['ADF']        = display_df['ADF_ZScore'].map('{:.3f}'.format)
    display_df['Hurst']      = display_df['Hurst_ZScore'].map('{:.3f}'.format)
    display_df['Half-life']  = display_df['HalfLife_ZScore'].map('{:.2f}'.format)

    baseline_sharpe = grid_df.loc[
        (grid_df['kappa'] == 5) & (grid_df['threshold'] == 1.5), 'Sharpe'
    ]
    if not baseline_sharpe.empty:
        display_df['ΔSharpe'] = (
            grid_df['Sharpe'] - baseline_sharpe.values[0]
        ).map('{:+.3f}'.format)
    else:
        display_df['ΔSharpe'] = '0.000'

    cols_to_show = [
        'κ', 'Threshold', 'Sharpe', 'ΔSharpe',
        'Ann. Ret.', 'Ann. Vol.', 'Max DD',
        'Trades', 'ADF', 'Hurst', 'Half-life'
    ]
    table_data = display_df[cols_to_show].values.tolist()

    fig, ax = plt.subplots(figsize=(17, len(display_df) * 0.45 + 1.8))
    fig.patch.set_facecolor('white')
    ax.axis('off')

    tbl = ax.table(
        cellText=table_data,
        colLabels=cols_to_show,
        cellLoc='center',
        loc='center'
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.4)

    # Header styling
    for j in range(len(cols_to_show)):
        tbl[0, j].set_facecolor('#2c3e50')
        tbl[0, j].set_text_props(color='white', fontweight='bold')

    # Highlight baseline row (κ=5, threshold=1.5)
    baseline_mask = (grid_df['kappa'] == 5) & (grid_df['threshold'] == 1.5)
    if baseline_mask.any():
        baseline_row = int(grid_df[baseline_mask].index[0]) + 1
        for j in range(len(cols_to_show)):
            tbl[baseline_row, j].set_facecolor('#f39c12')
            tbl[baseline_row, j].set_text_props(fontweight='bold')

    ax.set_title(
        'Section 4.4 — Sensitivity Analysis: κ (Shrinkage) × Tactical Threshold\n'
        'BL-Twitter Portfolio  |  Jan 2022 – Dec 2023  |  Baseline: κ = 5, |z*| = 1.5 (highlighted)',
        fontsize=11, fontweight='bold', pad=12
    )

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, 'KAPPA_SENS_table.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ Saved: {out_path}")


# =============================================================================
# 6. MAIN — SENSITIVITY LOOP
# =============================================================================

if __name__ == '__main__':

    preloaded = load_all_data()
    df_raw    = load_raw_tweets()

    total_runs = len(KAPPA_GRID) * len(THRESHOLD_GRID)
    print(f"{'='*60}")
    print(f"SENSITIVITY GRID: {len(KAPPA_GRID)} κ values × {len(THRESHOLD_GRID)} thresholds = {total_runs} backtests")
    print(f"{'='*60}\n")

    results = []
    run_idx = 0

    for kappa in KAPPA_GRID:

        print(f"── κ = {kappa} ── Computing signal...")
        signal_df = compute_signal(df_raw, kappa)

        adf_list, hurst_list, halflife_list = [], [], []
        for asset in ASSETS:
            asset_zscore = signal_df[signal_df['entreprise'] == asset]['z_score'].dropna()
            stats = compute_objective_metrics(asset_zscore)
            if not np.isnan(stats['ADF']):
                adf_list.append(stats['ADF'])
                hurst_list.append(stats['Hurst'])
                halflife_list.append(stats['HalfLife'])

        avg_adf      = np.nanmean(adf_list)      if adf_list      else np.nan
        avg_hurst    = np.nanmean(hurst_list)    if hurst_list    else np.nan
        avg_halflife = np.nanmean(halflife_list) if halflife_list else np.nan

        print(f"  > Z-score properties: ADF={avg_adf:.3f} | Hurst={avg_hurst:.3f} | Half-life={avg_halflife:.3f} days")

        for threshold in THRESHOLD_GRID:
            run_idx += 1
            print(f"  [{run_idx:02d}/{total_runs}] κ={kappa}, threshold={threshold} → backtest...", end=' ')

            metrics = run_backtest(signal_df, threshold, preloaded)

            row = {
                'kappa':            kappa,
                'threshold':        threshold,
                'ADF_ZScore':       avg_adf,
                'Hurst_ZScore':     avg_hurst,
                'HalfLife_ZScore':  avg_halflife,
                **metrics
            }
            results.append(row)

            print(f"Sharpe={metrics['Sharpe']:.3f} | Tactical trades={metrics['N Tactical Trades']}")

    # Save grid
    grid_df  = pd.DataFrame(results)
    csv_path = os.path.join(OUTPUT_DIR, 'KAPPA_SENS_grid.csv')
    grid_df.to_csv(csv_path, index=False)
    print(f"\n✅ Full grid saved: {csv_path}")

    print("\nGenerating figures...")
    plot_heatmap_sharpe(grid_df)
    plot_heatmap_trades(grid_df)
    plot_summary_table(grid_df)

    print(f"\n{'='*60}")
    print("SUMMARY — BL-Twitter Sharpe Ratio by configuration")
    print(f"{'='*60}")
    pivot_display = grid_df.pivot(index='kappa', columns='threshold', values='Sharpe')
    pivot_display.columns.name = 'Threshold |z|'
    pivot_display.index.name   = 'κ'
    print(pivot_display.round(3).to_string())