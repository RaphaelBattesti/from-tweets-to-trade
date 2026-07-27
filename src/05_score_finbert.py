# --- Repo-relative paths: every path below is resolved from the repository root,
# --- so the script runs identically on any machine. See README.md > Reproducing.
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

import pandas as pd
import torch
from transformers import pipeline
from tqdm import tqdm
import time

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
csv_input = "data/processed/5_dataset_cleaned_for_finbert.csv"
csv_output = "data/processed/6_tweets_scored_master_FinBERT.csv"

# Vérification de l'accélération matérielle
device = "mps" if torch.backends.mps.is_available() else -1
print(f"🚀 Utilisation du device : {device.upper() if isinstance(device, str) else 'CPU'}")

# ==========================================
# 🤖 CHARGEMENT DU MODÈLE
# ==========================================
print("📦 Chargement de FinBERT dans la mémoire...")
start_load = time.time()
finbert = pipeline(
    "text-classification",
    model="ProsusAI/finbert",
    top_k=None,
    device=device
)
print(f"✅ Modèle chargé en {time.time() - start_load:.1f} secondes.\n")

# ==========================================
# 🚀 EXÉCUTION DU SCORING AVEC SUIVI
# ==========================================
df = pd.read_csv(csv_input)
batch_size = 32
texts_list = df['text_clean'].fillna("").tolist()
total_tweets = len(df)

results = []

print(f"Analyse de {total_tweets} tweets...")

# Utilisation de tqdm avec des paramètres détaillés
# unit="batch" : affiche la progression par lot
# desc : le titre de la barre
# ncols=100 : largeur de la barre pour qu'elle reste lisible
with tqdm(total=total_tweets, desc="📊 Scoring FinBERT", unit="tweet", ncols=100) as pbar:
    for i in range(0, total_tweets, batch_size):
        # Sélection du lot
        batch_texts = texts_list[i: i + batch_size]

        # Troncation de sécurité
        batch_texts = [str(t)[:512] for t in batch_texts]

        try:
            # Inférence FinBERT
            outputs = finbert(batch_texts)

            # Extraction des scores
            for output in outputs:
                scores = {item['label']: item['score'] for item in output}
                polarity = scores['positive'] - scores['negative']

                results.append({
                    'finbert_pos': scores['positive'],
                    'finbert_neg': scores['negative'],
                    'finbert_neu': scores['neutral'],
                    'polarity_score': polarity
                })
        except Exception as e:
            print(f"\n⚠️ Erreur sur un lot à l'index {i}: {e}")
            # En cas d'erreur, on remplit avec du neutre pour ne pas décaler le fichier
            for _ in range(len(batch_texts)):
                results.append({'finbert_pos': 0, 'finbert_neg': 0, 'finbert_neu': 1, 'polarity_score': 0})

        # Mise à jour de la barre de progression
        pbar.update(len(batch_texts))

# ==========================================
# 💾 SAUVEGARDE
# ==========================================
print("\nFinalisation du fichier...")
df_scores = pd.DataFrame(results)
df_final = pd.concat([df.reset_index(drop=True), df_scores], axis=1)
df_final.to_csv(csv_output, index=False)

print(f"✅ Terminé ! Fichier master sauvegardé ici : {csv_output}")