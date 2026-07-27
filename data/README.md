# Data

## What is versioned

| File | Rows | Description |
|---|---|---|
| `raw/prices_yahoo_python.csv` | 2,616 | Daily log-returns, long format. Columns: `trading_date`, `entreprise`, `ticker`, `log_return`. Source: Yahoo Finance via `yfinance`, adjusted closes. |
| `raw/market_caps_monthly.csv` | 24 | Month-end market capitalisations in EUR, one column per asset. Input to the Black-Litterman equilibrium weight vector. |
| `processed/signal_final_FinBERT.csv` | 2,600 | The sentiment signal consumed by the backtest. Columns below. |

### `signal_final_FinBERT.csv`

| Column | Meaning |
|---|---|
| `trading_date` | Business day, 2022-01-03 → 2023-12-29 |
| `entreprise` | Adidas, BASF, Daimler, CRH, Philips |
| `n_tweets` | Tweets aggregated on that trading day (0 on 63 asset-days) |
| `raw_score` | Mean of P(positive) − P(negative) across the day's tweets |
| `prior_mean` | Expanding mean of past `raw_score`, `shift(1)` — strictly causal |
| `shrunk_score` | James-Stein estimator, κ = 1.5 |
| `z_score` | 21-day rolling z-score of `shrunk_score`, `min_periods = 10` |
| `signal_final` | 3-day EMA of `z_score` — the Black-Litterman view input |

2,600 rows = 5 assets × 520 business days.

## What is not versioned, and why

The two corpus files are excluded from Git:

| File | Size | Reason |
|---|---|---|
| `5_dataset_cleaned_for_finbert.csv` | 31 MB | Contains full tweet text; redistribution raises platform terms-of-service questions |
| `6_tweets_scored_master_FinBERT.csv` | 34 MB | Same, plus per-tweet FinBERT probabilities |
| `raw/tweets/<Company>/*.csv` | — | Raw Twikit exports, one file per asset-year |

Their schemas are documented below so scripts 01–06 can be re-run on a corpus collected independently. Available on request.

### Raw Twikit export (`raw/tweets/<Company>/<Company>_<year>_data.csv`)

`date` (e.g. `Wed Mar 02 14:31:05 +0000 2022`), `keyword`, `user`, `text`, `metrics`, `url`.
`tweet_id` and `username` are derived from `url` in script 01.

### After script 01 (`interim/tweets_filtered_botometer.csv`)

Adds `entreprise` (from `keyword`) and `langue` (langdetect). Bot accounts scored above 0.8 by Botometer X are dropped.

### After script 03/02 (`interim/dataset_translated.csv`, `interim/dataset_rebuilt.csv`)

Adds `text_translated`. Script 02 recovers rows broken by commas and newlines inside the tweet body during the Twikit CSV export, and rewrites with `QUOTE_ALL` so the file survives the next read.

### After script 04 (`processed/5_dataset_cleaned_for_finbert.csv`)

Adds `text_clean` — HTML entities decoded, URLs and mentions stripped, cashtags mapped to company names, ten financial emojis mapped to English phrases, minimum length 10 characters. Rows failing the filter carry `None`.

### After script 05 (`processed/6_tweets_scored_master_FinBERT.csv`)

Adds `finbert_pos`, `finbert_neg`, `finbert_neu`, `polarity_score` (= pos − neg).

## Collection parameters

- Library: `twikit`, Twitter public API
- Window: 2022-01-01 → 2023-12-31
- Two queries per asset: company name in natural language, plus the cashtag
- Cap: 30 tweets per asset per day (15 per keyword) — this cap is what anchors the Idzorek confidence denominator in script 08
- 57,339 raw tweets collected, 48,611 retained (84.78%)
