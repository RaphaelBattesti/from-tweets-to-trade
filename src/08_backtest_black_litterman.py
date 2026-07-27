"""
BL_Comparaison.py  —  v5
=========================
  [1] SANS BIAIS DE LOOK-AHEAD
  [2] TAUX SANS RISQUE UNIFIÉ rf=2.04% (OAT Zone Euro 2022, INSEE)
  [3] SHRINKAGE LEDOIT-WOLF
  [4] MARKET CAPS DYNAMIQUES
  [5] MAPPING CONFIANCE TWEETS — ancré au max de scraping (30 tweets)
  [6] SHARPE & SORTINO EXCÉDENTAIRES
  [7] REBALANCEMENT MENSUEL 1/N avec coûts (DeMiguel et al. 2009)
  [8] OVERLAY TACTIQUE TWITTER (v5)
      Architecture à deux couches (Grinold & Kahn, 2000) :
        • Couche stratégique : rebalancement BL mensuel (i % 21 == 0)
        • Couche tactique   : rebalancement daily si |z-score| > 1.2
      target_weights_bl initialisé à current_bl_weights pour éviter
      NameError les jours sans déclenchement.
  [9] LOG ORIGINE DES TRADES BL (v5)
      Compteurs séparés mensuel / tactique + print détaillé par trade.
"""

# --- Repo-relative paths: every path below is resolved from the repository root,
# --- so the script runs identically on any machine. See README.md > Reproducing.
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from pypfopt import black_litterman
from pypfopt.efficient_frontier import EfficientFrontier
from pypfopt.black_litterman import BlackLittermanModel
from pypfopt import objective_functions
from sklearn.covariance import LedoitWolf
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# 1. PARAMÈTRES ET CONFIGURATION
# =============================================================================
START_DATE                = '2022-01-01'
END_DATE                  = '2023-12-31'
PRE_PERIOD_START          = '2021-06-01'   # Buffer large pour ESTIMATION_WINDOW=63
TRADING_DAYS_YEAR         = 252
TRANSACTION_COST          = 0.001         # 10 bps aller (~20 bps aller-retour)
WEIGHT_TOLERANCE_BL       = 0.10           # Corridor 10% — BL Twitter
WEIGHT_TOLERANCE_PRIOR    = 0.05           # Corridor 5% — Prior dynamique
RF_RATE                   = 0.0204         # OAT Zone Euro 2022 (INSEE)
ESTIMATION_WINDOW         = 63             # Fenêtre d'estimation Σ, σ, δ, Π (3 mois)
REBAL_FREQUENCY           = 21             # Fréquence de rebalancement (1 mois)
MAX_TWEETS_DAY            = 30             # Capacité max de scraping/actif/jour
TACTICAL_SIGNAL_THRESHOLD = 1.5            # |z-score| min pour déclenchement tactique

TICKERS_MAP = {
    'Adidas':  'ADS.DE',
    'BASF':    'BAS.DE',
    'Daimler': 'DTG.DE',
    'CRH':     'CRH',
    'Philips': 'PHIA.AS'
}

# Proxy Daimler pour la pré-période uniquement (DTG.DE coté depuis déc. 2021)
TICKERS_MAP_PRE = {
    'Adidas':  'ADS.DE',
    'BASF':    'BAS.DE',
    'Daimler': 'MBG.DE',   # Mercedes-Benz — continuité historique Daimler AG
    'CRH':     'CRH',
    'Philips': 'PHIA.AS'
}

ASSETS = list(TICKERS_MAP.keys())

BASE_PATH     = '.'
PRICES_CSV    = f'{BASE_PATH}/prices_yahoo_python.csv'
SENTIMENT_CSV = f'{BASE_PATH}/signal_final_FinBERT.csv'
MCAPS_CSV     = f'{BASE_PATH}/market_caps_monthly.csv'

# =============================================================================
# 2. FONCTIONS UTILITAIRES
# =============================================================================

def ledoit_wolf_cov(returns_window: pd.DataFrame) -> pd.DataFrame:
    """Covariance annualisée par shrinkage Ledoit-Wolf."""
    lw = LedoitWolf().fit(returns_window.values)
    return pd.DataFrame(
        lw.covariance_ * TRADING_DAYS_YEAR,
        index=returns_window.columns,
        columns=returns_window.columns
    )


def compute_rolling_estimates(ret_window: pd.DataFrame,
                               mkt_prices_window: pd.Series,
                               mcaps_dict: dict) -> tuple:
    """
    Calcule sans look-ahead sur la fenêtre ESTIMATION_WINDOW :
    Σ (Ledoit-Wolf), σ, δ (aversion risque implicite), Π (prior équilibre).
    """
    cov = ledoit_wolf_cov(ret_window)
    vol = ret_window.std() * np.sqrt(TRADING_DAYS_YEAR)

    if len(mkt_prices_window) >= 5:
        delta = black_litterman.market_implied_risk_aversion(
            mkt_prices_window, frequency=TRADING_DAYS_YEAR, risk_free_rate=RF_RATE
        )
        delta = float(np.clip(delta, 1.0, 10.0))
    else:
        delta = 2.5   # Black & Litterman (1992)

    pi = black_litterman.market_implied_prior_returns(mcaps_dict, delta, cov)
    return cov, vol, delta, pi


def get_mcaps_for_date(date: pd.Timestamp, mcaps_df: pd.DataFrame) -> dict:
    """Market caps du dernier mois disponible ≤ date."""
    available = mcaps_df[mcaps_df['date'] <= date]
    if available.empty:
        available = mcaps_df.iloc[[0]]
    return {asset: float(available.iloc[-1][asset]) for asset in ASSETS}


# =============================================================================
# 3. CHARGEMENT DES DONNÉES
# =============================================================================
print("=" * 60)
print("--- 1. Loading the data ---")
print("=" * 60)

prices_raw = pd.read_csv(PRICES_CSV)
prices_raw['trading_date'] = pd.to_datetime(prices_raw['trading_date'])
prices_raw = prices_raw[prices_raw['entreprise'].isin(ASSETS)]

sentiment = pd.read_csv(SENTIMENT_CSV)
sentiment['trading_date'] = pd.to_datetime(sentiment['trading_date'])
sentiment = sentiment[sentiment['entreprise'].isin(ASSETS)]

mcaps_monthly = pd.read_csv(MCAPS_CSV)
mcaps_monthly['date'] = pd.to_datetime(mcaps_monthly['date'])
print(f"  Market caps mensuelles : {len(mcaps_monthly)} mois")

# Alignement temporel du sentiment
valid_dates = (prices_raw[prices_raw['trading_date'] >= START_DATE][['trading_date']]
               .drop_duplicates().sort_values('trading_date')
               .assign(next_valid_date=lambda df: df['trading_date']))

sentiment = sentiment.sort_values('trading_date')
sentiment_aligned = pd.merge_asof(
    sentiment, valid_dates, on='trading_date', direction='forward'
)

sentiment_agg = (sentiment_aligned
                 .groupby(['entreprise', 'next_valid_date'])
                 .agg(signal_final=('signal_final', 'mean'),
                      n_tweets=('n_tweets', 'sum'))
                 .reset_index()
                 .rename(columns={'next_valid_date': 'trading_date'}))

sentiment_agg['signal_final'] = (sentiment_agg
    .groupby('entreprise')['signal_final']
    .transform(lambda x: x.ewm(span=3, adjust=False).mean()))
sentiment_agg['n_tweets'] = (sentiment_agg
    .groupby('entreprise')['n_tweets']
    .transform(lambda x: x.rolling(window=3, min_periods=1).mean()))

panel_data = pd.merge(
    prices_raw[prices_raw['trading_date'].between(START_DATE, END_DATE)],
    sentiment_agg,
    on=['entreprise', 'trading_date'],
    how='inner'
)

# =============================================================================
# 4. PERFORMANCE MATRICES
# =============================================================================
returns_df = (panel_data
              .pivot(index='trading_date', columns='entreprise', values='log_return')
              .dropna()
              .reindex(columns=ASSETS))

simple_returns = np.exp(returns_df) - 1

# =============================================================================
# 5. EUROSTOXX 50
# =============================================================================
print("--- 2. Téléchargement Eurostoxx 50 ---")

market_prices_full = yf.download(
    "^STOXX50E", start=PRE_PERIOD_START, end=END_DATE,
    progress=False, auto_adjust=True
)["Close"]
if isinstance(market_prices_full, pd.DataFrame):
    market_prices_full = market_prices_full.iloc[:, 0]
market_prices_full = market_prices_full.dropna()
market_returns = market_prices_full.pct_change().dropna()

# =============================================================================
# 6. PRÉ-PÉRIODE — INITIALISATION SANS LOOK-AHEAD
# =============================================================================
print("--- 3. Initialisation pré-période (MBG.DE proxy Daimler) ---")

pre_prices_dict = {}
for name, ticker_str in TICKERS_MAP_PRE.items():
    hist = yf.download(
        ticker_str, start=PRE_PERIOD_START, end=START_DATE,
        progress=False, auto_adjust=True
    )['Close']
    if isinstance(hist, pd.DataFrame):
        hist = hist.iloc[:, 0]
    pre_prices_dict[name] = hist.dropna()

pre_prices_df = pd.DataFrame(pre_prices_dict).ffill().dropna()
pre_returns   = np.log(pre_prices_df / pre_prices_df.shift(1)).dropna()
pre_returns   = pre_returns.reindex(columns=ASSETS)

if len(pre_returns) < ESTIMATION_WINDOW:
    raise ValueError(
        f"Pré-période trop courte : {len(pre_returns)} jours "
        f"(minimum : {ESTIMATION_WINDOW}). Reculez PRE_PERIOD_START."
    )

pre_window     = pre_returns.tail(ESTIMATION_WINDOW)
mkt_pre_window = market_prices_full[
    market_prices_full.index < pd.Timestamp(START_DATE)
].tail(ESTIMATION_WINDOW)

mcaps_initial = get_mcaps_for_date(pd.Timestamp(START_DATE), mcaps_monthly)
cov_current, vol_current, delta_current, Pi_current = compute_rolling_estimates(
    pre_window, mkt_pre_window, mcaps_initial
)

print(f"  Fenêtre : {pre_window.index[0].date()} → {pre_window.index[-1].date()} "
      f"({len(pre_window)} jours)")
print(f"  δ initial : {delta_current:.4f}")

ef_init = EfficientFrontier(Pi_current, cov_current)
ef_init.add_objective(objective_functions.L2_reg, gamma=0.5)
w_init_dict     = ef_init.max_sharpe(risk_free_rate=RF_RATE)
w_prior_initial = np.array([w_init_dict.get(col, 0) for col in ASSETS])
w_equal         = np.full(len(ASSETS), 1.0 / len(ASSETS))

# =============================================================================
# 7. SIMULATION DYNAMIQUE WALK-FORWARD
# =============================================================================
print("--- 4. Walk-Forward Backtesting ---")

dates = returns_df.index

portfolio_prior_val = 100.0
portfolio_ew_val    = 100.0
portfolio_bl_val    = 100.0
portfolio_bench_val = 100.0

val_history_prior = []
val_history_ew    = []
val_history_bl    = []
val_history_bench = []

current_prior_weights = w_prior_initial.copy()
target_prior_weights  = w_prior_initial.copy()
current_ew_weights    = w_equal.copy()
current_bl_weights    = w_prior_initial.copy()
target_weights_bl     = w_prior_initial.copy()   # [8] Initialisation explicite

weights_history_bl    = []
weights_history_prior = []

turnover_history_bl    = []
costs_history_bl       = []
trades_count_bl        = 0
trades_origin_monthly_bl  = 0   # [9]
trades_origin_tactical_bl = 0   # [9]
trade_log_bl           = []     # [9] Full trade log — all 21 trades

turnover_history_prior = []
costs_history_prior    = []
trades_count_prior     = 0

turnover_history_ew = []
costs_history_ew    = []
trades_count_ew     = 0

for i, date in enumerate(dates):

    daily_ret     = simple_returns.loc[date].values
    bench_ret_day = float(market_returns.get(date, 0.0))
    if pd.isna(bench_ret_day):
        bench_ret_day = 0.0

    # ---- Rendements du jour ----
    ret_prior_day = float(np.dot(current_prior_weights, daily_ret))
    ret_ew_day    = float(np.dot(current_ew_weights,    daily_ret))
    ret_bl_day    = float(np.dot(current_bl_weights,    daily_ret))

    portfolio_prior_val *= (1 + ret_prior_day)
    portfolio_ew_val    *= (1 + ret_ew_day)
    portfolio_bl_val    *= (1 + ret_bl_day)
    portfolio_bench_val *= (1 + bench_ret_day)

    # ---- Drift buy-and-hold ----
    current_prior_weights = current_prior_weights * (1 + daily_ret) / (1 + ret_prior_day)
    current_ew_weights    = current_ew_weights    * (1 + daily_ret) / (1 + ret_ew_day)
    current_bl_weights    = current_bl_weights    * (1 + daily_ret) / (1 + ret_bl_day)

    # Initialisations quotidiennes
    turnover_today_bl    = 0.0
    cost_today_bl        = 0.0
    turnover_today_prior = 0.0
    cost_today_prior     = 0.0
    turnover_today_ew    = 0.0
    cost_today_ew        = 0.0
    target_weights_bl    = current_bl_weights.copy()   # [8] Reset daily — évite NameError

    # =========================================================================
    # REBALANCEMENT MENSUEL — mise à jour des estimateurs
    # =========================================================================
    if i % REBAL_FREQUENCY == 0:

        if i == 0:
            rolling_ret = pre_window
            mkt_window  = mkt_pre_window
        else:
            start_idx         = max(0, i - ESTIMATION_WINDOW)
            rolling_ret       = returns_df.iloc[start_idx:i]
            start_date_window = dates[start_idx]
            mkt_window        = market_prices_full[
                (market_prices_full.index >= start_date_window) &
                (market_prices_full.index < date)
            ]

        mcaps_current = get_mcaps_for_date(date, mcaps_monthly)

        cov_current, vol_current, delta_current, Pi_current = compute_rolling_estimates(
            rolling_ret, mkt_window, mcaps_current
        )

        try:
            ef_dyn = EfficientFrontier(Pi_current, cov_current)
            ef_dyn.add_objective(objective_functions.L2_reg, gamma=0.5)
            new_target_dict      = ef_dyn.max_sharpe(risk_free_rate=RF_RATE)
            target_prior_weights = np.array([new_target_dict.get(col, 0) for col in ASSETS])
        except Exception:
            pass

        # Rebalancement mensuel 1/N avec coûts
        turnover_today_ew = float(np.sum(np.abs(w_equal - current_ew_weights)))
        cost_today_ew     = turnover_today_ew * TRANSACTION_COST * portfolio_ew_val
        portfolio_ew_val -= cost_today_ew
        current_ew_weights = w_equal.copy()
        trades_count_ew   += 1

    # ---- Corridor Prior ----
    if np.max(np.abs(target_prior_weights - current_prior_weights)) > WEIGHT_TOLERANCE_PRIOR:
        turnover_today_prior = float(np.sum(np.abs(target_prior_weights - current_prior_weights)))
        cost_today_prior     = turnover_today_prior * TRANSACTION_COST * portfolio_prior_val
        portfolio_prior_val -= cost_today_prior
        current_prior_weights = target_prior_weights.copy()
        trades_count_prior   += 1

    # =========================================================================
    # BLACK-LITTERMAN AVEC SENTIMENT TWITTER — Architecture à deux couches [8]
    # Couche stratégique : mensuelle (i % REBAL_FREQUENCY == 0)
    # Couche tactique    : daily si |z-score| > TACTICAL_SIGNAL_THRESHOLD
    # =========================================================================
    daily_sentiment  = panel_data[panel_data['trading_date'] == date].set_index('entreprise')
    max_signal_today = daily_sentiment['signal_final'].abs().max() if not daily_sentiment.empty else 0.0
    is_monthly_rebal = (i % REBAL_FREQUENCY == 0)
    is_tactical      = (not daily_sentiment.empty) and (max_signal_today > TACTICAL_SIGNAL_THRESHOLD)

    if is_monthly_rebal or is_tactical:
        views_dict       = {}
        confidences_list = []

        for asset in ASSETS:
            if asset in daily_sentiment.index:
                s_score  = float(daily_sentiment.loc[asset, 'signal_final'])
                n_tweets = float(daily_sentiment.loc[asset, 'n_tweets'])

                views_dict[asset] = float(Pi_current[asset]) + (s_score * float(vol_current[asset]) * 0.1)

                if n_tweets == 0 or pd.isna(n_tweets):
                    confidence = 0.01
                else:
                    confidence = min((n_tweets / MAX_TWEETS_DAY) * 0.90, 0.95)
                confidences_list.append(confidence)
            else:
                views_dict[asset] = float(Pi_current[asset])
                confidences_list.append(0.01)

        try:
            bl_model = BlackLittermanModel(
                cov_current,
                pi=Pi_current,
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
                turnover_today_bl = float(np.sum(np.abs(target_weights_bl - current_bl_weights)))
                cost_today_bl     = turnover_today_bl * TRANSACTION_COST * portfolio_bl_val
                portfolio_bl_val -= cost_today_bl
                current_bl_weights = target_weights_bl.copy()
                trades_count_bl   += 1

                # [9] Log origine du trade
                if is_monthly_rebal and not is_tactical:
                    trades_origin_monthly_bl += 1
                    origin_label = "MONTHLY"
                    trigger      = "monthly rebalancing"
                elif is_tactical and not is_monthly_rebal:
                    trades_origin_tactical_bl += 1
                    origin_label = f"TACTICAL"
                    trigger      = f"|z|={max_signal_today:.2f} > {TACTICAL_SIGNAL_THRESHOLD}"
                else:
                    # Both monthly AND tactical triggered on same day
                    trades_origin_monthly_bl += 1
                    origin_label = "MONTHLY+TACTICAL"
                    trigger      = f"monthly + |z|={max_signal_today:.2f}"

                print(f"  [TRADE BL #{trades_count_bl:02d}] {date.date()} | "
                      f"{origin_label:18s} | turnover={turnover_today_bl:.1%} | {trigger}")

                # Capture full trade details for CSV export
                trade_log_bl.append({
                    'trade_no':        trades_count_bl,
                    'date':            date.date(),
                    'type':            origin_label,
                    'trigger':         trigger,
                    'max_z_signal':    round(max_signal_today, 4),
                    'turnover':        round(turnover_today_bl, 4),
                    'cost_bps':        round(turnover_today_bl * TRANSACTION_COST * 10000, 2),
                    'portfolio_value': round(portfolio_bl_val, 4),
                    **{f'w_{a}': round(float(current_bl_weights[j]), 4)
                       for j, a in enumerate(ASSETS)},
                })

        except Exception:
            pass

    # ---- Historiques ----
    val_history_prior.append(portfolio_prior_val)
    val_history_ew.append(portfolio_ew_val)
    val_history_bench.append(portfolio_bench_val)
    val_history_bl.append(portfolio_bl_val)

    weights_history_bl.append(current_bl_weights.copy())
    weights_history_prior.append(current_prior_weights.copy())

    turnover_history_bl.append(turnover_today_bl)
    costs_history_bl.append(cost_today_bl)
    turnover_history_prior.append(turnover_today_prior)
    costs_history_prior.append(cost_today_prior)
    turnover_history_ew.append(turnover_today_ew)
    costs_history_ew.append(cost_today_ew)

portfolio_value = pd.DataFrame({
    'Euro Stoxx 50 (Benchmark)':       val_history_bench,
    'Dynamic Prior (3M Rolling Risk)': val_history_prior,
    'Equally Weighted (1/N)':          val_history_ew,
    'BL Twitter Sentiment (Dynamic)':  val_history_bl,
}, index=dates)

# =============================================================================
# 8. CALCUL DES KPIs
# =============================================================================
print("--- 5. Calcul des KPIs ---")

daily_returns_all = portfolio_value.pct_change().dropna()


def calculate_advanced_metrics(returns, turnover_list=None, cost_list=None, trades=0):
    ann_return = (1 + returns).prod() ** (TRADING_DAYS_YEAR / len(returns)) - 1
    ann_vol      = returns.std() * np.sqrt(TRADING_DAYS_YEAR)
    sharpe       = (ann_return - RF_RATE) / ann_vol if ann_vol > 0 else 0.0

    downside_vol = returns[returns < 0].std() * np.sqrt(TRADING_DAYS_YEAR)
    sortino      = (ann_return - RF_RATE) / downside_vol if downside_vol > 0 else 0.0

    cum_ret      = (1 + returns).cumprod()
    max_dd       = ((cum_ret - cum_ret.cummax()) / cum_ret.cummax()).min()

    gains  = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    omega  = gains / losses if losses > 0 else np.nan

    ann_turnover   = (np.sum(turnover_list) / (len(returns) / TRADING_DAYS_YEAR)) if turnover_list is not None else 0.0
    total_cost_pct = (np.sum(cost_list) / 100.0) if cost_list is not None else 0.0

    return ann_return, ann_vol, sharpe, sortino, max_dd, omega, ann_turnover, total_cost_pct, trades


metrics = {}
metrics['Dynamic Prior (3M Rolling Risk)'] = calculate_advanced_metrics(
    daily_returns_all['Dynamic Prior (3M Rolling Risk)'],
    turnover_history_prior, costs_history_prior, trades_count_prior)

metrics['Equally Weighted (1/N)'] = calculate_advanced_metrics(
    daily_returns_all['Equally Weighted (1/N)'],
    turnover_history_ew, costs_history_ew, trades_count_ew)

metrics['Euro Stoxx 50 (Benchmark)'] = calculate_advanced_metrics(
    daily_returns_all['Euro Stoxx 50 (Benchmark)'])

metrics['BL Twitter Sentiment (Dynamic)'] = calculate_advanced_metrics(
    daily_returns_all['BL Twitter Sentiment (Dynamic)'],
    turnover_history_bl, costs_history_bl, trades_count_bl)

df_metrics = pd.DataFrame.from_dict(
    metrics, orient='index',
    columns=['Ann. Return', 'Ann. Volatility', 'Sharpe Ratio', 'Sortino Ratio',
             'Max Drawdown', 'Omega Ratio', 'Ann. Turnover', 'Total Costs (%)', 'Total Trades']
)

print(f"\n=== FINAL RESULTS "
      f"(rf={RF_RATE:.2%}, est.={ESTIMATION_WINDOW}j, rebal.={REBAL_FREQUENCY}j, "
      f"tactical signal threshold={TACTICAL_SIGNAL_THRESHOLD}) ===")
format_funcs = {
    'Ann. Return':     '{:.2%}'.format,
    'Ann. Volatility': '{:.2%}'.format,
    'Sharpe Ratio':    '{:.2f}'.format,
    'Sortino Ratio':   '{:.2f}'.format,
    'Max Drawdown':    '{:.2%}'.format,
    'Omega Ratio':     '{:.2f}'.format,
    'Ann. Turnover':   '{:.2%}'.format,
    'Total Costs (%)': '{:.2%}'.format,
    'Total Trades':    '{:.0f}'.format,
}
df_display = df_metrics.copy()
for col in df_display.columns:
    df_display[col] = df_display[col].map(format_funcs[col])
print(df_display.to_string())

# [9] Résumé origine des trades BL
print(f"\n=== ORIGIN OF TRADES BL TWITTER ===")
print(f"  Monthly          : {trades_origin_monthly_bl:3d} trades "
      f"({trades_origin_monthly_bl / max(trades_count_bl, 1):.0%})")
print(f"  Tactical         : {trades_origin_tactical_bl:3d} trades "
      f"({trades_origin_tactical_bl / max(trades_count_bl, 1):.0%})")
print(f"  Monthly+Tactical : {trades_count_bl - trades_origin_monthly_bl - trades_origin_tactical_bl:3d} trades")
print(f"  Total            : {trades_count_bl:3d} trades")

# [9] Detailed trade log table
if trade_log_bl:
    df_trades = pd.DataFrame(trade_log_bl)
    print(f"\n=== FULL TRADE LOG — BL-TWITTER ({len(df_trades)} trades) ===")
    display_cols = ['trade_no', 'date', 'type', 'trigger', 'max_z_signal',
                    'turnover', 'cost_bps', 'portfolio_value']
    print(df_trades[display_cols].to_string(index=False))

    # -------------------------------------------------------------------------
    # MULTI-HORIZON ANALYSIS — cumulative return after each trade
    # Horizons: J+1, J+5, J+10, J+21
    # Rationale: FinBERT signal is smoothed by EMA(3) + z-score rolling(21j)
    #   → expected to have effect over several days, not just J+1
    #   → J+5  : consistent with Sprenger et al. (2014) predictability horizon
    #   → J+10 : consistent with typical signal half-life
    #   → J+21 : one full rebalancing cycle
    # -------------------------------------------------------------------------
    HORIZONS = [1, 5, 10, 21]
    returns_series = daily_returns_all['BL Twitter Sentiment (Dynamic)']

    for h in HORIZONS:
        cum_ret_list = []
        hit_list     = []
        for _, row in df_trades.iterrows():
            trade_date   = pd.Timestamp(row['date'])
            future_dates = returns_series.index[returns_series.index > trade_date]
            if len(future_dates) >= h:
                # Cumulative return over the next h trading days
                horizon_rets = returns_series.loc[future_dates[:h]]
                cum_ret      = (1 + horizon_rets).prod() - 1
                cum_ret_list.append(round(cum_ret, 6))
                hit_list.append(1 if cum_ret > 0 else 0)
            else:
                cum_ret_list.append(np.nan)
                hit_list.append(np.nan)

        df_trades[f'cum_ret_t{h}'] = cum_ret_list
        df_trades[f'hit_t{h}']     = hit_list

    # ---- Console summary ----
    print(f"\n{'─'*72}")
    print(f"  MULTI-HORIZON HIT RATE & MEAN CUMULATIVE RETURN AFTER TRADE")
    print(f"  (Hit = cumulative return > 0 over the horizon)")
    print(f"{'─'*72}")
    print(f"  {'Horizon':<10} {'All trades':>20} {'Tactical only':>22}")
    print(f"  {'':─<10} {'hit rate / mean ret':>20} {'hit rate / mean ret':>22}")

    tactical_trades = df_trades[df_trades['type'].str.contains('TACTICAL')]

    for h in HORIZONS:
        col_hit = f'hit_t{h}'
        col_ret = f'cum_ret_t{h}'

        all_hit  = df_trades[col_hit].mean()
        all_ret  = df_trades[col_ret].mean()
        all_n    = df_trades[col_hit].notna().sum()

        if len(tactical_trades) > 0:
            tac_hit = tactical_trades[col_hit].mean()
            tac_ret = tactical_trades[col_ret].mean()
            tac_n   = tactical_trades[col_hit].notna().sum()
            tac_str = f"{tac_hit:.1%} / {tac_ret:+.2%} (n={tac_n})"
        else:
            tac_str = "n/a"

        all_str = f"{all_hit:.1%} / {all_ret:+.2%} (n={all_n})"
        print(f"  J+{h:<8} {all_str:>20} {tac_str:>22}")

    print(f"{'─'*72}")

    # ---- Binomial test against 50% for each horizon (Pesaran & Timmermann 1992) ----
    from scipy.stats import binomtest
    print(f"\n  BINOMIAL TEST — H0: hit rate = 50% (random)")
    print(f"  {'Horizon':<10} {'All trades p-val':>20} {'Tactical p-val':>18}")
    for h in HORIZONS:
        col_hit  = f'hit_t{h}'
        all_hits = df_trades[col_hit].dropna()
        p_all    = binomtest(int(all_hits.sum()), int(len(all_hits)), 0.5,
                             alternative='greater').pvalue
        p_all_str = f"{p_all:.3f}{'*' if p_all < 0.1 else ''}"

        if len(tactical_trades) > 0:
            tac_hits  = tactical_trades[col_hit].dropna()
            p_tac     = binomtest(int(tac_hits.sum()), int(len(tac_hits)), 0.5,
                                  alternative='greater').pvalue
            p_tac_str = f"{p_tac:.3f}{'*' if p_tac < 0.1 else ''}"
        else:
            p_tac_str = "n/a"

        print(f"  J+{h:<8} {p_all_str:>20} {p_tac_str:>18}")
    print(f"  (* p < 0.10)")
    print(f"{'─'*72}")

# =============================================================================
# 9. VISUALISATION
# =============================================================================
os.makedirs('outputs', exist_ok=True)
sns.set_theme(style="whitegrid")
asset_colors = sns.color_palette("Set3", n_colors=len(ASSETS))

COLORS = {
    'Euro Stoxx 50 (Benchmark)':       '#7f8c8d',
    'Dynamic Prior (3M Rolling Risk)': '#4575b4',
    'Equally Weighted (1/N)':          '#27ae60',
    'BL Twitter Sentiment (Dynamic)':  '#d73027',
}

# Figure 1 : Courbes de valeur
fig1, ax1 = plt.subplots(figsize=(12, 7))
for col in portfolio_value.columns:
    lw = 2.5 if 'BL' in col else 1.5
    ax1.plot(portfolio_value.index, portfolio_value[col],
             label=col, color=COLORS[col], linewidth=lw)
ax1.set_title(
    f'Comparison of portfolio strategies (2022–2023)\n'
    f'Est. {ESTIMATION_WINDOW}j · Rebal. {REBAL_FREQUENCY}j · '
    f'Tactical overlay |z|>{TACTICAL_SIGNAL_THRESHOLD} · rf={RF_RATE:.2%}',
    fontsize=13, fontweight='bold'
)
ax1.set_ylabel('Portfolio value (base 100)')
ax1.set_xlabel('Date')
ax1.legend(loc='upper left')
plt.tight_layout()
plt.savefig('outputs/01_equity_curves_comparison.png', dpi=300)

# Figure 2 : Allocation BL Twitter
fig2, ax2 = plt.subplots(figsize=(12, 6))
weights_bl_df = pd.DataFrame(weights_history_bl, index=dates, columns=ASSETS)
ax2.stackplot(weights_bl_df.index, weights_bl_df.T,
              labels=weights_bl_df.columns, colors=asset_colors, alpha=0.8)
ax2.set_title('Changes to the allowance — BL Twitter Sentiment', fontsize=13, fontweight='bold')
ax2.set_ylabel('Weighting in the portfolio')
ax2.set_xlabel('Date')
ax2.margins(x=0, y=0)
ax2.legend(loc='upper left', bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.savefig('outputs/02_weights_evolution_bl.png', dpi=300)

# Figure 3 : Allocation Prior dynamique
fig3, ax3 = plt.subplots(figsize=(12, 6))
weights_prior_df = pd.DataFrame(weights_history_prior, index=dates, columns=ASSETS)
ax3.stackplot(weights_prior_df.index, weights_prior_df.T,
              labels=weights_prior_df.columns, colors=asset_colors, alpha=0.8)
ax3.set_title('Changes to the allowance — Prior Dynamique', fontsize=13, fontweight='bold')
ax3.set_ylabel('Weighting in the portfolio')
ax3.set_xlabel('Date')
ax3.margins(x=0, y=0)
ax3.legend(loc='upper left', bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.savefig('outputs/03_weights_evolution_prior.png', dpi=300)

plt.show()
print("\n✓ Figures sauvegardées dans outputs/")

# =============================================================================
# 10. EXPORT DES DONNÉES POUR LE SCRIPT DE TESTS ÉCONOMÉTRIQUES
# =============================================================================
print("\n--- 6. Export des données pour tests économétriques ---")

# Valeurs des portefeuilles (base 100)
portfolio_value.to_csv('outputs/portfolio_values.csv')

# Rendements daily de chaque portefeuille
daily_returns_all.to_csv('outputs/daily_returns.csv')

# Poids historiques BL Twitter
pd.DataFrame(
    weights_history_bl, index=dates, columns=ASSETS
).to_csv('outputs/weights_bl.csv')

# Poids historiques Prior dynamique
pd.DataFrame(
    weights_history_prior, index=dates, columns=ASSETS
).to_csv('outputs/weights_prior.csv')

# Panel data complet (rendements + signal aligné)
panel_data.to_csv('outputs/panel_data.csv', index=False)

# Métriques de performance
df_metrics.to_csv('outputs/performance_metrics.csv')

# Historiques de turnover et coûts
pd.DataFrame({
    'turnover_bl': turnover_history_bl,
    'costs_bl': costs_history_bl,
    'turnover_prior': turnover_history_prior,
    'costs_prior': costs_history_prior,
    'turnover_ew': turnover_history_ew,
    'costs_ew': costs_history_ew,
}, index=dates).to_csv('outputs/turnover_costs.csv')

# Métadonnées du backtest (paramètres utilisés)
pd.Series({
    'START_DATE': START_DATE,
    'END_DATE': END_DATE,
    'RF_RATE': RF_RATE,
    'ESTIMATION_WINDOW': ESTIMATION_WINDOW,
    'REBAL_FREQUENCY': REBAL_FREQUENCY,
    'TRANSACTION_COST': TRANSACTION_COST,
    'WEIGHT_TOLERANCE_BL': WEIGHT_TOLERANCE_BL,
    'WEIGHT_TOLERANCE_PRIOR': WEIGHT_TOLERANCE_PRIOR,
    'TACTICAL_SIGNAL_THRESHOLD': TACTICAL_SIGNAL_THRESHOLD,
    'MAX_TWEETS_DAY': MAX_TWEETS_DAY,
    'TRADING_DAYS_YEAR': TRADING_DAYS_YEAR,
    'ASSETS': str(ASSETS),
    'trades_count_bl': trades_count_bl,
    'trades_origin_monthly_bl': trades_origin_monthly_bl,
    'trades_origin_tactical_bl': trades_origin_tactical_bl,
}).to_csv('outputs/backtest_metadata.csv', header=['value'])

print("✓ Fichiers exportés dans outputs/ :")
print("    portfolio_values.csv     — valeurs des 4 portefeuilles")
print("    daily_returns.csv        — rendements daily")
print("    weights_bl.csv           — poids BL Twitter")
print("    weights_prior.csv        — poids Prior dynamique")
print("    panel_data.csv           — rendements + signal FinBERT")
print("    performance_metrics.csv  — KPIs")
print("    turnover_costs.csv       — turnover et coûts par stratégie")
print("    backtest_metadata.csv    — paramètres du backtest")

# [9] Export full trade log
if trade_log_bl:
    df_trades_export = pd.DataFrame(trade_log_bl)
    # Merge horizon columns computed above
    horizon_cols = [c for c in df_trades.columns
                    if c.startswith('cum_ret_t') or c.startswith('hit_t')]
    df_trades_export = df_trades_export.merge(
        df_trades[['trade_no'] + horizon_cols], on='trade_no', how='left'
    )
    df_trades_export.to_csv('outputs/trade_log_bl.csv', index=False)
    print("    trade_log_bl.csv         — log complet des trades BL "
          "(date, type, turnover, poids, hit rates J+1/5/10/21)")