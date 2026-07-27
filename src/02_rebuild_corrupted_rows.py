# --- Repo-relative paths: every path below is resolved from the repository root,
# --- so the script runs identically on any machine. See README.md > Reproducing.
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

import pandas as pd
import io
import numpy as np

# Charger le fichier traduit mal parsé
df = pd.read_csv("data/interim/dataset_translated.csv", low_memory=False)

cols = ['date','keyword','user','text','metrics','url',
        'tweet_id','username','entreprise','langue','text_translated']

# Séparer les lignes saines des lignes corrompues
lignes_saines = df[df['entreprise'].notna()].copy()
lignes_corrompues = df[df['entreprise'].isna()].copy()

# Parmi les corrompues : séparer récupérables (longues) des perdues (courtes)
longues = lignes_corrompues[lignes_corrompues['date'].str.len() > 35]
courtes = lignes_corrompues[lignes_corrompues['date'].str.len() <= 35]

print(f"Lignes saines     : {len(lignes_saines)}")
print(f"Récupérables      : {len(longues)}")
print(f"Perdues (tronquées): {len(courtes)}")

# Récupérer les lignes longues par re-parsing
recuperees = []
echecs = 0
for raw in longues['date']:
    try:
        parsed = pd.read_csv(io.StringIO(raw), header=None, names=cols)
        recuperees.append(parsed)
    except:
        echecs += 1

df_rec = pd.concat(recuperees, ignore_index=True) if recuperees else pd.DataFrame(columns=cols)
print(f"Récupérées avec succès : {len(df_rec)} ({echecs} échecs)")

# Reconstruire le dataset complet
df_final = pd.concat([lignes_saines[cols], df_rec], ignore_index=True)

# Trier par entreprise et date
df_final['date_sort'] = pd.to_datetime(
    df_final['date'].str[:30],
    format='%a %b %d %H:%M:%S %z %Y',
    errors='coerce'
)
df_final = df_final.sort_values(['entreprise','date_sort']).drop(columns='date_sort')

# Sauvegarder avec quoting correct — c'est ça qui évite le bug à la prochaine lecture
df_final.to_csv('data/interim/dataset_rebuilt.csv', index=False, quoting=1)  # quoting=1 = QUOTE_ALL

print(f"\nDataset reconstruit : {len(df_final)} lignes (vs {len(lignes_saines)} avant fix)")
print(f"Gain net           : +{len(df_final) - len(lignes_saines)} tweets récupérés")