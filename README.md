# From Tweets to Trade

**Portfolio optimization with a Twitter sentiment index: a Black-Litterman overlay tested on 48,611 tweets and 15 econometric tests.**

Master 2 Financial Economics thesis — Université Paris 1 Panthéon-Sorbonne, supervised by Prof. Jean-Bernard Chatelain.

[**Interactive summary**](https://master-thesis-battesti.lovable.app) · [**Full thesis (PDF)**](thesis/From_Tweets_to_Trade_Battesti_2026.pdf)

---

## The question

Does a sentiment index built from financial tweets significantly improve the risk-adjusted performance of a Black-Litterman portfolio, relative to a passive benchmark, a naive 1/N strategy, and — the decisive comparison — the same Black-Litterman model without any Twitter view?

## The answer

**No, and the value of this work is in showing precisely why.**

The FinBERT signal is stationary (ADF p < 0.001 on all five assets) but carries no exploitable predictive content: no Granger causality at any lag, predictive R² below 0.2%, and a directional hit rate of 46.2% — below chance. The BL-Twitter portfolio ends the two-year backtest at 104.07 against 101.41 for the same model without the signal, but sub-period decomposition attributes that gap entirely to a **geometric compounding effect** built in 2022, not to signal quality. Run the same 2023 return off the same capital base and the overlay *destroys* value.

The binding constraint is corpus density: 15–25 tweets per asset per day, against 9.8M tweets in Bollen, Mao & Zeng (2011) and 3M in Greyling & Rossouw (2022). At that density, estimation variance dominates the signal, and James-Stein shrinkage mitigates but cannot repair it.

> Demonstrating rigorously that a signal does *not* work, and explaining exactly why, is as valuable as finding one that does. This thesis does not conclude that Twitter sentiment is unusable — it defines the density, stability and non-redundancy conditions a future implementation would need to meet.

### Headline results (2022-01-01 → 2023-12-31, 497 trading days, net of costs)

| Strategy | Ann. return | Ann. vol | Sharpe | Max DD | Turnover | Costs | Trades |
|---|---|---|---|---|---|---|---|
| **BL-Twitter** | +1.50% | 27.22% | −0.020 | −40.15% | 6.30×/yr | 1.07% | 21 |
| Dynamic Prior (BL, no view) | +0.17% | 27.00% | −0.069 | −42.02% | 2.61×/yr | 0.44% | 16 |
| Equally weighted (1/N) | −1.43% | 25.64% | −0.135 | −41.08% | 0.60×/yr | 0.09% | 24 |
| Euro Stoxx 50 (benchmark) | +2.96% | 19.61% | +0.047 | −24.47% | — | — | — |

| Regime | BL-Twitter | Dynamic Prior | ΔSharpe |
|---|---|---|---|
| 2022 (bear) | −28.87% (SR −0.99) | −32.30% (SR −1.11) | **+0.118** |
| 2023 (bull) | +45.26% (SR +1.92) | +48.66% (SR +2.10) | **−0.177** |

The sign flip between regimes is the most analytically interesting result in the thesis — and, with only 9 tactical interventions over two years, the one most in need of a longer sample before it can be called an effect rather than noise.

---

## Method

**Signal — eight strictly causal transformations.** No step at date *t* uses information posted after *t*; an earlier version of the pipeline computed the shrinkage prior on the full-period mean, introducing look-ahead bias. That error was identified, corrected, and the signal fully regenerated.

| # | Step | Detail |
|---|---|---|
| 1 | Raw FinBERT score | P(positive) − P(negative), per tweet (`ProsusAI/finbert`) |
| 2 | James-Stein shrinkage | κ = 1.5, calibrated empirically (see below) |
| 3 | Causal prior | Expanding mean over past scores only, `shift(1)` |
| 4 | Temporal alignment | Weekend tweets folded into the next trading day |
| 5 | Forward fill | 63 of 2,600 asset-days have zero tweets |
| 6 | Rolling z-score | 21-day window, `min_periods = 10` |
| 7 | EMA smoothing | span = 3, matching the 2–3 day transmission lag in Bollen et al. (2011) |
| 8 | Final signal | Continuous, centred on zero, σ ≈ 0.65 |

**κ calibration.** Rather than picking a shrinkage constant by convention, κ is estimated from the data: for each asset, trading days are split at the median tweet count, and κ* is the ratio of raw-score variance on low-volume days to variance on high-volume days — an estimate of the share of dispersion attributable to sampling noise. Median κ* = 1.46 across the five assets (0.90 for BASF to 2.53 for CRH), hence κ = 1.5.

**Portfolio — two-layer Black-Litterman** (Grinold & Kahn, 2000). A strategic layer rebalances every 21 trading days; a tactical layer fires only when max |z| > 1.5. Both are filtered through a tolerance corridor (10% BL-Twitter, 5% Prior). Σ is estimated by Ledoit-Wolf shrinkage on a 63-day rolling window, δ by reverse optimisation clipped to [1.0, 10.0], view confidence by Idzorek's method scaled to daily tweet volume, τ = 0.05, max-Sharpe with L2 regularisation (γ = 0.5) via PyPortfolioOpt. Transaction costs: 10 bps one-way.

**Tests.** Ten on the signal (ADF, Jarque-Bera, Granger, multi-horizon OLS-HAC, lagged correlations, Chow, event study, binomial, tail asymmetry, pooled binomial) and five on the portfolios (Ledoit-Wolf bootstrap Sharpe, Jensen alpha HAC, rolling Sharpe, Kolmogorov-Smirnov, Mann-Whitney). Each is mapped to one of the four research hypotheses in `src/09_econometric_tests.py`.

---

## Repository structure

```
├── src/
│   ├── 01_clean_raw_tweets.py            Merge, deduplicate, Botometer X bot filter, language detection
│   ├── 02_rebuild_corrupted_rows.py      Re-parse rows broken by the Twikit CSV export
│   ├── 03_translate_to_english.py        Translate the 40.5% non-English corpus
│   ├── 04_clean_for_finbert.py           Cashtags, financial emojis, URLs, mentions, length filter
│   ├── 05_score_finbert.py               ProsusAI/finbert inference (MPS/CPU, batched)
│   ├── 06_build_sentiment_signal.py      Shrinkage, causal prior, z-score, EMA + κ calibration
│   ├── 07_universe_statistics.py         Betas, market caps, correlation matrix
│   ├── 08_backtest_black_litterman.py    Two-layer BL backtest + three benchmarks
│   ├── 09_econometric_tests.py           S1–S10 and P1–P5
│   ├── 10_sensitivity_kappa_threshold.py 25-configuration robustness grid (κ × |z*|)
│   └── 11_subperiod_analysis.py          2022 vs 2023 regime decomposition
├── data/
│   ├── raw/          prices_yahoo_python.csv, market_caps_monthly.csv
│   ├── interim/      intermediate artefacts (gitignored)
│   └── processed/    signal_final_FinBERT.csv — the signal used by the backtest
├── outputs/          figures, metrics and logs written by the scripts
└── thesis/           full PDF
```

## Reproducing

```bash
git clone https://github.com/RaphaelBattesti/from-tweets-to-trade.git
cd from-tweets-to-trade
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/08_backtest_black_litterman.py   # backtest, writes to outputs/
python src/09_econometric_tests.py          # S1–S10 and P1–P5
python src/11_subperiod_analysis.py         # 2022 vs 2023
```

Scripts 08 through 11 run directly from the versioned data. Every path is resolved from the repository root, so scripts work from any working directory.

Scripts 01 through 06 rebuild the signal from the raw tweet corpus, which is **not versioned here**: the two corpus files weigh 65 MB and redistributing tweet text raises platform terms-of-service questions. `data/README.md` documents the schema of each intermediate file so the pipeline can be re-run on a corpus collected independently. Script 01 additionally requires a RapidAPI key for Botometer X, read from the `RAPIDAPI_KEY` environment variable.

Tweet collection itself used the `twikit` library against Twitter's public API, capped at 30 tweets per asset per day. That collection script is not included, as the API surface it targets no longer behaves as it did in 2024.

## Documented limitations

Every constraint below is measured and carried through the analysis rather than relegated to an appendix.

- **Five assets.** An operational consequence of scraping limits, not a design choice. It deprives Black-Litterman of the diversification that makes it worthwhile and makes the 1/N benchmark unusually hard to beat (DeMiguel, Garlappi & Uppal, 2009).
- **Endogenous selection.** The five assets are the *most tweeted* in the Euro Stoxx 50, so results do not generalise to the index.
- **Single two-year window.** Two regimes cannot separate a signal effect from backtest timing. No out-of-sample validation.
- **Machine translation.** 40.5% of the corpus was translated before scoring; translation error produces a FinBERT score disconnected from the original sentiment, undetectable ex post.
- **FinBERT domain shift.** `ProsusAI/finbert` is fine-tuned on English, US-centric financial corpora (Reuters TRC2, Financial PhraseBank) and applied here to translated European retail tweets.
- **Constant risk-free rate.** rf = 2.04% held fixed while €STR moved from −0.58% to +3.90%, which inflates 2023 Sharpe ratios.
- **Constant transaction costs.** 10 bps ignores market impact and spread widening in exactly the stressed regimes where the tactical overlay fires.

## Next steps the results make priority

1. **Markov regime-switching overlay** — activate the tactical layer only in bear regimes, testing the +0.118 / −0.177 asymmetry formally rather than observing it.
2. **Rolling κ** — the optimal shrinkage varies from 0.90 to 2.53 across assets and plausibly over time; a 63-day rolling estimate would adapt it, at an overfitting cost requiring out-of-sample control.
3. **Lift the density constraint** — 30–50 assets filtered at 50+ tweets/day via the paid API. This is the prerequisite for everything else.
4. **Out-of-sample validation on 2024** — the cheapest decisive test of whether any of this generalises.

## Stack

Python · pandas · NumPy · statsmodels · scikit-learn (Ledoit-Wolf) · PyPortfolioOpt · Hugging Face Transformers (FinBERT) · PyTorch · yfinance · Matplotlib · Seaborn

## Author

**Raphaël Battesti** — M2 Financial Economics, Paris 1 Panthéon-Sorbonne · currently M1 Data & AI for Finance (Mines Paris PSL × Albert School), looking for a quantitative finance apprenticeship.

[LinkedIn](https://www.linkedin.com/in/raphael-battesti/) · [Email](mailto:raphaelbattesti@icloud.com)

## License

Code released under the MIT License (see `LICENSE`). The thesis text and figures are © 2026 Raphaël Battesti, all rights reserved.
