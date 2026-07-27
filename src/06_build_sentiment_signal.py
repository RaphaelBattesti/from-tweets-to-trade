# --- Repo-relative paths: every path below is resolved from the repository root,
# --- so the script runs identically on any machine. See README.md > Reproducing.
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

import pandas as pd
import numpy as np

# ==========================================
# 1. PARAMÈTRES ET CHEMIN D'ACCÈS
# ==========================================
fichier_actuel = 'data/processed/6_tweets_scored_master_FinBERT.csv'
nom_export     = 'data/processed/signal_final_FinBERT.csv'

START_DATE = '2022-01-01'
END_DATE   = '2023-12-31'
kappa      = 1.5
z_window   = 21
sma_window = 3

print(f"⚙️ Chargement des données depuis : {fichier_actuel}")
df = pd.read_csv(fichier_actuel, on_bad_lines='skip', low_memory=False)

# ==========================================
# 2. PRÉTRAITEMENT DES DATES ET WEEK-ENDS
# ==========================================
print("📅 Traitement des dates et bascule des week-ends sur le lundi...")
df['date_clean'] = df['date'].astype(str).str[:30]
df['datetime']   = pd.to_datetime(df['date_clean'], format='%a %b %d %H:%M:%S %z %Y', errors='coerce')

lignes_avant = len(df)
df = df.dropna(subset=['datetime']).copy()
lignes_apres = len(df)
if lignes_avant - lignes_apres > 0:
    print(f"⚠️ {lignes_avant - lignes_apres} lignes mal formatées ont été ignorées.")

df['day_of_week'] = df['datetime'].dt.dayofweek
df['trading_date'] = pd.to_datetime(df['datetime'].dt.date)

df.loc[df['day_of_week'] == 5, 'trading_date'] += pd.Timedelta(days=2)
df.loc[df['day_of_week'] == 6, 'trading_date'] += pd.Timedelta(days=1)

# ==========================================
# 3. AGRÉGATION JOURNALIÈRE ET SHRINKAGE
# ==========================================
print("📊 Agrégation des scores et calcul du Shrinkage...")
daily_stats = df.groupby(['entreprise', 'trading_date']).agg(
    n_tweets=('polarity_score', 'count'),
    raw_score=('polarity_score', 'mean')
).reset_index()

# ==========================================
# 3b. CALIBRATION EMPIRIQUE DE κ (variance within/between)
# ==========================================
# Méthode : pour chaque actif, on sépare les jours selon le volume de tweets.
#   - Jours "faible volume" (n ≤ médiane) : le score brut est supposé bruité
#   - Jours "fort volume"  (n >  médiane) : le score brut est supposé fiable
# Le ratio var_faible / var_fort estime le nombre de pseudo-observations (prior)
# nécessaires pour équilibrer signal et bruit → c'est κ* empirique.
# Si κ* ≈ κ = 5 sur la majorité des actifs, le choix est empiriquement justifié.
# Référence : Efron & Morris (1977), James-Stein shrinkage estimation.

print("\n" + "=" * 55)
print("🔬 CALIBRATION EMPIRIQUE DE κ (variance within/between)")
print("=" * 55)

kappa_calibration = []

for asset, grp in daily_stats.groupby('entreprise'):
    grp = grp[grp['n_tweets'] > 0].copy()   # Exclure les jours sans tweets (pas de raw_score)

    if len(grp) < 10:
        print(f"  ⚠️  {asset} : données insuffisantes pour calibrer κ (n={len(grp)})")
        continue

    median_tweets = grp['n_tweets'].median()
    low_vol  = grp[grp['n_tweets'] <= median_tweets]['raw_score']
    high_vol = grp[grp['n_tweets'] >  median_tweets]['raw_score']

    var_low  = low_vol.var()
    var_high = high_vol.var()

    # Ratio = κ* empirique ; garde-fous contre division par zéro ou variance nulle
    if var_high > 1e-8 and len(low_vol) >= 5 and len(high_vol) >= 5:
        kappa_star = var_low / var_high
    else:
        kappa_star = np.nan

    kappa_calibration.append({
        'Asset':          asset,
        'n_jours_actifs': len(grp),
        'médiane_tweets': median_tweets,
        'n_faible_vol':   len(low_vol),
        'n_fort_vol':     len(high_vol),
        'var_faible_vol': round(var_low,  6),
        'var_fort_vol':   round(var_high, 6),
        'kappa_star':     round(kappa_star, 2) if not np.isnan(kappa_star) else np.nan,
    })

df_kappa_cal = pd.DataFrame(kappa_calibration)

print(df_kappa_cal.to_string(index=False))
print()

valid_kappa = df_kappa_cal['kappa_star'].dropna()
if len(valid_kappa) > 0:
    kappa_median = valid_kappa.median()
    kappa_mean   = valid_kappa.mean()
    print(f"  κ* médian (tous actifs) : {kappa_median:.2f}")
    print(f"  κ* moyen  (tous actifs) : {kappa_mean:.2f}")
    print(f"  κ  retenu dans le modèle: {kappa}")
    gap = abs(kappa - kappa_median)
    if gap <= 2:
        print(f"  ✅ Écart |κ − κ*médian| = {gap:.2f} → choix empiriquement cohérent")
    else:
        print(f"  ⚠️  Écart |κ − κ*médian| = {gap:.2f} → à commenter dans le mémoire")

# Export pour intégration dans le mémoire
df_kappa_cal.to_csv('outputs/kappa_calibration.csv', index=False)
print(f"\n  📁 Tableau exporté : outputs/kappa_calibration.csv")
print("=" * 55 + "\n")

# Prior causal : expanding mean sur le passé uniquement (shift(1) exclut le jour courant)
daily_stats = daily_stats.sort_values(['entreprise', 'trading_date'])

daily_stats['prior_mean'] = daily_stats.groupby('entreprise')['raw_score'].transform(
    lambda x: x.expanding().mean().shift(1)
)
daily_stats['prior_mean'] = daily_stats['prior_mean'].fillna(0.0)  # Premier jour → prior neutre

daily_stats['shrunk_score'] = (
    (daily_stats['n_tweets'] / (daily_stats['n_tweets'] + kappa)) * daily_stats['raw_score'] +
    (kappa / (daily_stats['n_tweets'] + kappa)) * daily_stats['prior_mean']
)

# ==========================================
# 4. RÉINDEXATION SUR CALENDRIER FIXE
# ==========================================
print("🗓️ Remplissage des jours ouvrés sans activité...")

# Calendrier fixe sur toute la période de backtest — indépendant du premier tweet
dates_ouvre = pd.bdate_range(start=START_DATE, end=END_DATE)

calendriers = []
for entreprise in daily_stats['entreprise'].unique():
    df_dates = pd.DataFrame({
        'trading_date': dates_ouvre,
        'entreprise': entreprise
    })
    calendriers.append(df_dates)

df_calendrier_complet = pd.concat(calendriers, ignore_index=True)
df_calendrier_complet['trading_date'] = pd.to_datetime(df_calendrier_complet['trading_date'])
daily_stats['trading_date'] = pd.to_datetime(daily_stats['trading_date'])

daily_stats = pd.merge(
    df_calendrier_complet, daily_stats,
    on=['entreprise', 'trading_date'], how='left'
)

daily_stats = daily_stats.sort_values(['entreprise', 'trading_date'])
daily_stats['n_tweets'] = daily_stats['n_tweets'].fillna(0)

# Jours sans tweets : hérite du dernier shrunk_score connu (forward fill causal)
# Logique : en l'absence d'information nouvelle, le sentiment d'hier est la meilleure estimation
daily_stats['shrunk_score'] = daily_stats.groupby('entreprise')['shrunk_score'].transform(
    lambda x: x.ffill()  # ✅ remplace fillna(method='ffill'), déprécié depuis pandas 2.0
)
daily_stats['shrunk_score'] = daily_stats['shrunk_score'].fillna(0.0)  # Avant le premier tweet → neutre

# Conserver prior_mean pour traçabilité sur les jours interpolés
daily_stats['prior_mean'] = daily_stats.groupby('entreprise')['prior_mean'].transform(
    lambda x: x.ffill()
)
daily_stats['prior_mean'] = daily_stats['prior_mean'].fillna(0.0)

# ==========================================
# 5. Z-SCORE ET LISSAGE (SIGNAL CONTINU)
# ==========================================
print("📈 Calcul du signal final (Z-Score + Moyenne Mobile)...")
daily_stats = daily_stats.sort_values(['entreprise', 'trading_date'])

# min_periods=10 pour éviter les z-scores instables en début de fenêtre
daily_stats['z_score'] = daily_stats.groupby('entreprise')['shrunk_score'].transform(
    lambda x: (
        (x - x.rolling(window=z_window, min_periods=10).mean()) /
        (x.rolling(window=z_window, min_periods=10).std() + 1e-8)
    )
)

daily_stats['signal_final'] = daily_stats.groupby('entreprise')['z_score'].transform(
    lambda x: x.rolling(window=sma_window, min_periods=1).mean()
)

daily_stats['signal_final'] = daily_stats['signal_final'].fillna(0)

# ==========================================
# 6. CONTRÔLE QUALITÉ
# ==========================================
print("\n" + "=" * 55)
print("📊 BILAN DU SIGNAL")
print("=" * 55)
print(f"Période couverte     : {daily_stats['trading_date'].min().date()} → {daily_stats['trading_date'].max().date()}")
print(f"Observations totales : {len(daily_stats)}")
print(f"Jours sans tweets    : {(daily_stats['n_tweets'] == 0).sum()}")
print(f"Z-score NaN          : {daily_stats['z_score'].isna().sum()}")
print(f"Signal final NaN     : {daily_stats['signal_final'].isna().sum()}")
print()
print("Par actif :")
print(daily_stats.groupby('entreprise').agg(
    n_jours          =('trading_date',   'count'),
    n_zero_tweets    =('n_tweets',       lambda x: (x == 0).sum()),
    tweets_moy       =('n_tweets',       'mean'),
    signal_mean      =('signal_final',   'mean'),
    signal_std       =('signal_final',   'std'),
    n_signaux_tactiq =('signal_final',   lambda x: (x.abs() > 1.2).sum())
).round(4).to_string())
print("=" * 55)

# ==========================================
# 7. EXPORTATION
# ==========================================
daily_stats.to_csv(nom_export, index=False)
print(f"\n✅ Fichier sauvegardé : {nom_export}")
print(daily_stats.head())

# ==========================================
# 8. GRAPHIQUE — FinBERT Raw Score Over Time
# ==========================================
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

COLORS = {
    'Adidas':  '#1a6faf',
    'BASF':    '#e07b00',
    'CRH':     '#2a9d4e',
    'Daimler': '#c0392b',
    'Philips': '#7b2fbe'
}

# Use daily_stats already in memory — filter days with at least 1 tweet
plot_df = daily_stats[daily_stats['n_tweets'] > 0].copy()
plot_df['date'] = pd.to_datetime(plot_df['trading_date'])

actifs = ['Adidas', 'BASF', 'CRH', 'Daimler', 'Philips']
fig, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=True)
fig.patch.set_facecolor('white')

for ax, actif in zip(axes, actifs):
    sub    = plot_df[plot_df['entreprise'] == actif].set_index('date').sort_index()
    raw    = sub['raw_score']
    smooth = raw.rolling(21, min_periods=5, center=True).mean()
    mean   = raw.mean()

    # Shaded area — green when positive, red when negative
    ax.fill_between(smooth.index, 0, smooth,
                    where=smooth >= 0, color=COLORS[actif], alpha=0.25)
    ax.fill_between(smooth.index, 0, smooth,
                    where=smooth < 0,  color='#d62728',       alpha=0.20)

    # Daily raw score (faint) + rolling mean (solid)
    ax.plot(raw.index,    raw,    color=COLORS[actif], alpha=0.15, linewidth=0.6)
    ax.plot(smooth.index, smooth, color=COLORS[actif], linewidth=2.0)

    # Reference lines
    ax.axhline(0,    color='black',       linewidth=0.8, linestyle='--', alpha=0.5)
    ax.axhline(mean, color=COLORS[actif], linewidth=0.9, linestyle=':',  alpha=0.7)

    # Q3 2022 shading
    ax.axvspan(pd.Timestamp('2022-07-01'), pd.Timestamp('2022-09-30'),
               color='#888888', alpha=0.08, zorder=0)

    # Formatting
    ax.set_ylabel('FinBERT\nRaw Score', fontsize=9, labelpad=4)
    ax.set_title(actif, fontsize=10, fontweight='bold',
                 loc='left', pad=3, color=COLORS[actif])
    ax.set_ylim(-0.45, 0.55)
    ax.yaxis.set_tick_params(labelsize=8)
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Period mean label
    ax.text(pd.Timestamp('2023-12-20'), mean + 0.025,
            f'mean = {mean:.3f}', fontsize=8,
            color=COLORS[actif], ha='right', va='bottom')

# Q3 2022 label on top panel
axes[0].text(pd.Timestamp('2022-08-15'), 0.47, 'Q3 2022',
             fontsize=8, ha='center', color='#555555', style='italic')

# X-axis: quarterly ticks
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)

# Legend on top panel
legend_elements = [
    Line2D([0], [0], color='gray', linewidth=2.0,
           label='21-day rolling mean'),
    Line2D([0], [0], color='gray', linewidth=0.6, alpha=0.4,
           label='Daily raw score'),
    Line2D([0], [0], color='gray', linewidth=0.9, linestyle=':',  alpha=0.7,
           label='Period mean'),
]
axes[0].legend(handles=legend_elements, fontsize=8,
               loc='upper right', framealpha=0.85)

# Title
fig.suptitle(
    'FinBERT Sentiment Score — Daily Raw Score and 21-Day Rolling Mean by Asset\n'
    'Jan 2022 – Dec 2023',
    fontsize=12, fontweight='bold', y=0.999
)

plt.tight_layout(rect=[0, 0, 1, 0.998])

# Save
nom_graphique = 'outputs/figures/graphique_rawscore_temporel.png'
plt.savefig(nom_graphique, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\n✅ Graphique sauvegardé : {nom_graphique}")
plt.show()