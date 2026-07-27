# --- Repo-relative paths: every path below is resolved from the repository root,
# --- so the script runs identically on any machine. See README.md > Reproducing.
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

import pandas as pd
import botometer
import os
from langdetect import detect, DetectorFactory

# Fixer la seed de langdetect pour avoir des résultats constants
DetectorFactory.seed = 0

# ==========================================
# CONFIGURATION
# ==========================================
rapidapi_key = os.environ.get("RAPIDAPI_KEY")
if not rapidapi_key:
    raise SystemExit(
        "Missing RAPIDAPI_KEY environment variable.\n"
        "Botometer X is queried through RapidAPI. Set it with:\n"
        "    export RAPIDAPI_KEY=your_key_here"
    )

fichiers_csv = [
    "data/raw/tweets/Daimler/daimler_2022_data.csv",
    "data/raw/tweets/Daimler/Daimler_2023_data.csv",
    "data/raw/tweets/Adidas/Adidas_2022_data.csv",
    "data/raw/tweets/Adidas/Adidas_2023_data.csv",
    "data/raw/tweets/BASF/BASF_2023_data.csv",
    "data/raw/tweets/BASF/SBASF_2022_2_data.csv",
    "data/raw/tweets/BASF/SBASF_2022_data.csv",
    "data/raw/tweets/Philips/Philips_2022_data.csv",
    "data/raw/tweets/Philips/Phlips_2023_data.csv",
    "data/raw/tweets/CRH/CRH_2022_data.csv",
    "data/raw/tweets/CRH/CRH_2023_data.csv"
]

csv_output_path = "data/interim/tweets_filtered_botometer.csv"

# ==========================================
# ÉTAPE 1 : Chargement et Harmonisation
# ==========================================
print("1. Chargement et fusion des fichiers CSV...")
liste_dataframes = []

for fichier in fichiers_csv:
    if os.path.exists(fichier):
        try:
            # Lecture robuste avec auto-détection du séparateur (virgules ou tabulations)
            df_temp = pd.read_csv(fichier, sep=None, engine='python', on_bad_lines='skip')

            # HARMONISATION : On met toutes les colonnes en minuscules pour éviter les conflits (Text vs text)
            df_temp.columns = df_temp.columns.str.strip().str.lower()

            liste_dataframes.append(df_temp)
            print(f" -> Chargé : {os.path.basename(fichier)} ({len(df_temp)} lignes)")
        except Exception as e:
            print(f" -> ❌ ERREUR LECTURE {os.path.basename(fichier)} : {e}")
    else:
        print(f" -> ATTENTION : Fichier introuvable : {fichier}")

if not liste_dataframes:
    print("❌ Erreur critique : Aucun fichier n'a pu être chargé. Arrêt du script.")
    exit()

df = pd.concat(liste_dataframes, ignore_index=True)
total_initial = len(df)
print(f"\nTotal des lignes brutes chargées : {total_initial}")

# ==========================================
# ÉTAPE 1.5 : Extraction des métadonnées (Username & ID)
# ==========================================
# Si la colonne tweet_id n'existe pas, on l'extrait de l'URL
if 'tweet_id' not in df.columns and 'url' in df.columns:
    df['tweet_id'] = df['url'].astype(str).str.extract(r'/status/(\d+)')[0]

# Le "User" dans tes CSV est le nom d'affichage. Botometer a besoin du pseudo (@) qu'on trouve dans l'URL.
if 'username' not in df.columns and 'url' in df.columns:
    df['username'] = df['url'].astype(str).str.extract(r'/(?:x|twitter)\.com/([^/]+)/')[0]

# ==========================================
# ÉTAPE 2 : Nettoyage (Bruit, Agrégation, Doublons)
# ==========================================
print("\n2. Nettoyage des données...")

# 2.1 Standardisation des entreprises (on utilise 'keyword' qui a été mis en minuscule)
keyword_mapping = {
    'Philips': 'Philips', '$PHG': 'Philips',
    'CRH': 'CRH', '$CRH': 'CRH',
    'Daimler': 'Daimler', '$DTG.DE': 'Daimler',
    'BASF': 'BASF', '$BAS.DE': 'BASF',
    'Adidas': 'Adidas', '$ADS.DE': 'Adidas'
}
if 'keyword' in df.columns:
    df['entreprise'] = df['keyword'].astype(str).str.strip().map(keyword_mapping)


# 2.2 Suppression des tweets "Bruit" (Erreurs d'encodage)
def est_bruit(texte):
    if not isinstance(texte, str): return True
    caracteres_bruit = ['„', 'É', 'Â', 'ç', 'Ê', 'æ', '§', 'Å', 'Ç', '™', 'î', 'º', 'ï', '¬']
    return sum(1 for char in texte if char in caracteres_bruit) > 5


masque_bruit = df['text'].apply(est_bruit)
df_sans_bruit = df[~masque_bruit]
tweets_bruit_supprimes = len(df) - len(df_sans_bruit)

# 2.3 Suppression des doublons (via l'ID extrait)
df_sans_doublons = df_sans_bruit.drop_duplicates(subset=['tweet_id'], keep='first')
doublons_supprimes = len(df_sans_bruit) - len(df_sans_doublons)

df = df_sans_doublons

# ==========================================
# ÉTAPE 3 : Filtrage Botometer X
# ==========================================
print("\n3. Filtrage des bots via l'API Botometer X...")

# On supprime les vides pour éviter de faire planter l'API
unique_accounts = df['username'].dropna().unique().tolist()
bom = botometer.BotometerX(rapidapi_key=rapidapi_key)


def chunker(seq, size):
    return (seq[pos:pos + size] for pos in range(0, len(seq), size))


bot_scores = {}
print(f"Interrogation de l'API pour {len(unique_accounts)} comptes uniques (par lots de 100)...")

try:
    for i, chunk in enumerate(chunker(unique_accounts, 100)):
        print(f" -> Traitement du lot {i + 1} / {len(unique_accounts) // 100 + 1}...")

        # NOUVELLE FONCTION POUR BOTOMETER X
        scores_reponse = bom.get_botscores_in_batch(usernames=chunk)

        for data in scores_reponse:
            if 'bot_score' in data and 'username' in data:
                # La nouvelle API renvoie directement le pseudo et le score
                username_api = data['username']
                bot_scores[username_api] = data['bot_score']

except Exception as e:
    print(f"Erreur API (le traitement continue avec les scores récupérés) : {e}")


def is_valid_account(username):
    score = bot_scores.get(username)
    if score is None: return True
    if score > 0.8: return False
    return True


masque_valides = df['username'].apply(is_valid_account)
df_clean = df[masque_valides].copy()
bots_supprimes = len(df) - len(df_clean)

# ==========================================
# ÉTAPE 4 : Détection de la langue
# ==========================================
print("\n4. Détection des langues sur les tweets conservés...")


def detecter_langue(texte):
    try:
        if len(str(texte).strip()) > 3:
            return detect(str(texte))
        return "inconnu"
    except:
        return "inconnu"


df_clean['langue'] = df_clean['text'].apply(detecter_langue)

# ==========================================
# ÉTAPE 5 : Sauvegarde et Bilan
# ==========================================
print("\n5. Sauvegarde en cours...")
df_clean.to_csv(csv_output_path, index=False)
total_final = len(df_clean)

print("\n" + "=" * 40)
print("📊 BILAN STATISTIQUE DU NETTOYAGE")
print("=" * 40)
print(f"Total initial (brut) : {total_initial} tweets")
print(f" ❌ Bruit supprimé   : -{tweets_bruit_supprimes}")
print(f" ❌ Doublons retirés : -{doublons_supprimes}")
print(f" ❌ Bots exclus      : -{bots_supprimes}")
print("-" * 40)
print(f"✅ TOTAL CONSERVÉ   : {total_final} tweets")
print("=" * 40)

print("\n🌍 RÉPARTITION DES LANGUES (Top 10)")
print("-" * 40)
stats_langues = df_clean['langue'].value_counts().head(10)
for lang, count in stats_langues.items():
    pourcentage = (count / total_final) * 100
    print(f" - {lang.upper():<5} : {count} tweets ({pourcentage:.1f}%)")

print(f"\n✅ Fichier final prêt et sauvegardé ici :\n{csv_output_path}")