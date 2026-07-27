# --- Repo-relative paths: every path below is resolved from the repository root,
# --- so the script runs identically on any machine. See README.md > Reproducing.
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

import pandas as pd
import time
from deep_translator import GoogleTranslator

# ⚠️ ATTENTION : L'input est maintenant ton fichier PARTIELLEMENT TRADUIT
csv_fichier = "data/interim/dataset_translated.csv"

print("1. Chargement du fichier de reprise...")
try:
    df = pd.read_csv(csv_fichier)
except Exception as e:
    print(f"❌ Erreur de lecture : {e}")
    exit()

# Sécurité : on s'assure qu'il n'y a pas de valeurs "NaN" qui feraient planter la comparaison
df['text'] = df['text'].fillna('')
df['text_translated'] = df['text_translated'].fillna('')

# 2. IDENTIFICATION DES RESTANTS
# On cherche les non-anglais dont la traduction est encore identique au texte d'origine
masque_a_traduire = (
        (df['langue'] != 'en') &
        (df['langue'] != 'inconnu') &
        (df['text'] == df['text_translated']) &
        (df['text'] != '')
)

index_a_traduire = df[masque_a_traduire].index.tolist()

print(f"2. Reprise du travail : Il reste {len(index_a_traduire)} tweets à traduire !")

if len(index_a_traduire) == 0:
    print("🎉 Tous les tweets sont déjà traduits ! Tu n'as plus rien à faire.")
    exit()

# 3. TRADUCTION
traducteur = GoogleTranslator(source='auto', target='en')
print("3. Redémarrage de la traduction...")

for i, index in enumerate(index_a_traduire):
    texte_original = str(df.at[index, 'text'])

    try:
        texte_traduit = traducteur.translate(texte_original)
        df.at[index, 'text_translated'] = texte_traduit
    except Exception as e:
        print(f"Erreur sur le tweet (Index {index}) : {e}")
        # On ne fait rien, il gardera le texte original

    # Sauvegarde et affichage tous les 100 tweets
    if (i + 1) % 100 == 0:
        print(f" -> {i + 1} / {len(index_a_traduire)} nouveaux tweets traduits...")
        df.to_csv(csv_fichier, index=False)  # On écrase le fichier avec les nouvelles avancées

    # Pause obligatoire
    time.sleep(0.3)

# 4. SAUVEGARDE FINALE
print("\n4. Sauvegarde finale...")
df.to_csv(csv_fichier, index=False)
print("✅ Traduction 100% terminée cette fois-ci !")