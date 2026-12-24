"""Partie 6 : vecteurs BERT des biographies Wikipédia (texte brut -> vecteur de sens).

Rôle : transformer la biographie de chaque artiste en un vecteur de 256 nombres, qui résume son sens.
C'est exactement ce que lyrics_bert.py fait pour les paroles : même modèle, mêmes réglages. Les
raisons de ces choix sont dans lyrics_bert.py.

Lancement : uv run python src/p6_text_mining/biographies_bert.py
Besoins :
  - les pages Wikipédia data/3_scraped/wikipedia/artists_wikipedia.csv ;
  - la table commune data/4_common_dataset/common_dataset.csv, pour la liste des artistes ;
  - de préférence une carte graphique NVIDIA, comme pour les paroles.

Étapes :
  1. load_biographies() : lit la biographie de chaque artiste ;
  2. save_vectors() : calcule et enregistre le vecteur de tous les artistes.

Pas de fuite vers le test : le modèle est déjà entraîné et on ne le modifie pas. Il n'apprend rien
sur nos artistes, donc les mêmes vecteurs servent partout, même dans une validation croisée.

Sortie :
  - data/6_text_mining/biographies_bert.parquet : main_artist + les colonnes bert_0 à bert_255
    Si ce fichier existe déjà, les vecteurs ne sont pas recalculés (le supprimer pour les refaire).
"""
import sys
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from p6_text_mining.lyrics_bert import compute_vectors  # noqa: E402  (la même lecture que pour les paroles)

PART_TITLE = "PARTIE 6 : BERT SUR LES BIOGRAPHIES"


def load_biographies():
    """La biographie de chaque artiste de la table commune : une ligne par artiste."""
    artists = pd.read_csv(config.COMMON_PATH, usecols=["main_artist"]).drop_duplicates().sort_values("main_artist")
    wikipedia = pd.read_csv(config.WIKIPEDIA_ARTISTS_PATH, usecols=["main_artist", "biography"])
    artists = artists.merge(wikipedia, on="main_artist", how="left", validate="one_to_one")

    # Contrôles
    print(f"{len(artists)} artistes, dont {artists['biography'].isna().sum()} sans biographie")
    print(f"Longueur médiane : {artists['biography'].str.split().str.len().median():.0f} mots")
    return artists


def save_vectors(artists):
    """Calcule et enregistre les vecteurs : main_artist + une colonne par dimension."""
    # truncate_dim : ne garde que les 256 premiers nombres de chaque vecteur
    model = SentenceTransformer(config.BERT_MODEL, truncate_dim=config.BERT_SIZE)
    print(f"Calcul sur : {model.device} (cuda = carte graphique, cpu = processeur)")
    if model.device.type == "cuda":
        model.half()   # nombres sur 16 bits au lieu de 32 : plus rapide, et deux fois moins de mémoire

    columns = [f"bert_{i}" for i in range(config.BERT_SIZE)]
    vectors = pd.DataFrame(compute_vectors(artists["biography"], model), columns=columns)
    print(f"Vecteurs : {vectors.shape[0]} artistes x {vectors.shape[1]} dimensions")

    vectors.insert(0, "main_artist", artists["main_artist"].values)
    vectors.to_parquet(config.BIOGRAPHIES_BERT_PATH, index=False)
    print(f"Vecteurs -> {config.BIOGRAPHIES_BERT_PATH.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    print_section("Construction des vecteurs")
    df = load_biographies()

    if config.BIOGRAPHIES_BERT_PATH.exists():
        print(f"Vecteurs déjà calculés : {config.BIOGRAPHIES_BERT_PATH.relative_to(config.ROOT)} "
              "(supprime ce fichier pour les refaire)")
    else:
        save_vectors(df)
