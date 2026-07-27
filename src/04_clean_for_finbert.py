# --- Repo-relative paths: every path below is resolved from the repository root,
# --- so the script runs identically on any machine. See README.md > Reproducing.
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

import pandas as pd
import re
import html

# ==========================================
# ⚙️ CONFIGURATION DES CHEMINS
# ==========================================
csv_input = "data/interim/dataset_rebuilt.csv"
csv_output = "data/processed/5_dataset_cleaned_for_finbert.csv"

FINANCIAL_EMOJI_MAP = {
    "🚀": " rocket surge ", "📈": " upwards trend ", "📉": " downwards trend ",
    "🔥": " hot trend ", "💎": " hold diamond hands ", "💰": " money profit ",
    "🐻": " bearish market ", "🐂": " bullish market ", "⚠️": " warning risk ",
    "🛑": " stop sell "
}

COMPANY_CASHTAGS = {
    '$phg': 'philips', '$crh': 'crh', '$dtg.de': 'daimler', '$dtg': 'daimler',
    '$bas.de': 'basf', '$bas': 'basf', '$ads.de': 'adidas', '$ads': 'adidas'
}

def clean_tweet_for_finbert(text):
    if not isinstance(text, str) or not text.strip():
        return None  # ✅ None, pas ""

    # 1. Entités HTML
    text = html.unescape(text)

    # 2. URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)

    # 3. Cashtags → noms d'entreprise (avant lowercasing)
    text_lower = text.lower()
    for cashtag, name in COMPANY_CASHTAGS.items():
        text_lower = text_lower.replace(cashtag, name)
    text = text_lower  # on passe en minuscules APRES les remplacements

    # 4. Emojis financiers
    for emoji_char, replacement in FINANCIAL_EMOJI_MAP.items():
        text = text.replace(emoji_char, replacement)

    # 5. Autres emojis (nécessite pip install emoji)
    try:
        import emoji
        text = emoji.replace_emoji(text, replace='')
    except ImportError:
        text = re.sub(r'[^\x00-\x7F\u00C0-\u024F\u0370-\u03FF]+', ' ', text)

    # 6. Mentions @user
    text = re.sub(r'@\w+', '', text)

    # 7. Hashtags #mot → mot
    text = re.sub(r'#(\w+)', r'\1', text)

    # 8. Lettres répétées
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)

    # 9. Espaces
    text = re.sub(r'\s+', ' ', text).strip()

    # 10. Filtre longueur minimale
    if len(text) < 10:
        return None  # ✅ trop court pour être informatif

    return text

# Pipeline
df = pd.read_csv(csv_input)
df['text_clean'] = df['text_translated'].apply(clean_tweet_for_finbert)

# Stats de nettoyage
total = len(df)
valides = df['text_clean'].notna().sum()
print(f"Tweets valides : {valides}/{total} ({valides/total*100:.1f}%)")
print(f"Filtrés        : {total-valides} ({(total-valides)/total*100:.1f}%)")

df.to_csv(csv_output, index=False, quoting=1)  # quoting=1 = QUOTE_ALL