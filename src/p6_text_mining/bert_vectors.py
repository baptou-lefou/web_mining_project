"""Partie 6, script 4 sur 5 : vecteurs BERT des paroles et des biographies (texte brut -> vecteur de sens).

Rôle : transformer chaque texte en un vecteur qui résume son sens (exercice 8b du cours). Le TF-IDF
et Doc2Vec partent d'une liste de mots. BERT lit les phrases : le sens d'un mot dépend des mots qui
l'entourent. On utilise un modèle de type SBERT, une version de BERT entraînée pour que deux textes
de sens proche aient des vecteurs proches.

Deux sortes de textes, lues par le même modèle, avec les mêmes réglages :
  - les paroles : un vecteur par chanson ;
  - les biographies Wikipédia : un vecteur par artiste.

Lancement : uv run python src/p6_text_mining/bert_vectors.py
Besoins :
  - les paroles nettoyées data/4_common_dataset/lyrics_clean.parquet, et non les lemmes : BERT a
    besoin des mots vides, de l'ordre des mots et de la ponctuation ;
  - les pages Wikipédia data/3_scraped/wikipedia/artists_wikipedia.csv ;
  - la table commune data/4_common_dataset/common_dataset.csv, pour la liste des morceaux et des artistes ;
  - une connexion internet la 1re fois, pour télécharger le modèle (environ 600 Mo) ;
  - de préférence une carte graphique NVIDIA : elle est utilisée automatiquement. Sans elle, le
    calcul marche aussi, mais il est beaucoup plus long.

Étapes :
  1. load_lyrics() et load_biographies() : lisent les textes ;
  2. justify_model() : montre pourquoi on a besoin d'un modèle qui lit de longs textes ;
  3. save_vectors() : calcule et enregistre les vecteurs, pour les paroles puis pour les biographies.

Pas de fuite vers le test : le modèle est déjà entraîné et on ne le modifie pas. Il n'apprend rien
sur nos textes, donc les mêmes vecteurs servent partout, même dans une validation croisée.

Sorties :
  - data/6_text_mining/lyrics_bert.parquet : track_id + les colonnes bert_0 à bert_255
  - data/6_text_mining/biographies_bert.parquet : main_artist + les colonnes bert_0 à bert_255
    Si un de ces fichiers existe déjà, il n'est pas recalculé (le supprimer pour le refaire).
  - results/6_text_mining/lyrics/
      bert_model_choice.csv  texte perdu selon le nombre de tokens que lit le modèle (+ image)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from outils.files import check_file, save_table  # noqa: E402

PART_TITLE = "PARTIE 6 : VECTEURS BERT DES PAROLES ET DES BIOGRAPHIES"

# Pourquoi modernbert-embed-base (config.BERT_MODEL) ?
# Un modèle BERT ne lit qu'un nombre limité de tokens (un token = un mot ou un morceau de mot) et
# ignore la suite. Celui du cours, all-MiniLM-L6-v2, s'arrête à 256 : il couperait la plupart de nos
# chansons (tableau bert_model_choice). Celui-ci lit jusqu'à 8 192 tokens, donc les chansons en
# entier et en une seule fois, sauf une.
TOKEN_LIMITS = {
    "sentence-transformers/all-MiniLM-L6-v2": 256,   # modèle du cours
    config.BERT_MODEL: 8192,                         # modèle retenu
}

# Pourquoi 256 dimensions (config.BERT_SIZE), alors que le modèle en donne 768 ?
#   - le modèle est entraîné pour ça (méthode « Matryoshka ») : l'essentiel de l'information est
#     dans les 256 premiers nombres. 256 est la taille réduite prévue par ses auteurs, pas une
#     valeur prise au hasard. Dans leurs tests, le score moyen passe seulement de 62,6 à 61,2 ;
#   - le train a 18 952 morceaux : cela fait 74 morceaux par colonne avec 256 dimensions, contre 25
#     avec 768. Moins de colonnes, c'est moins de risque de surapprentissage et un XGBoost plus rapide ;
#   - il n'y a rien à apprendre sur nos données. Une PCA réduirait aussi la taille, mais il faudrait
#     la réapprendre dans chaque pli pour éviter une fuite.
# À ne pas confondre avec les 256 tokens du modèle du cours : ici, c'est la taille du vecteur en
# sortie. Le texte, lui, est lu en entier.

# Le modèle a été entraîné avec ce mot devant chaque document : ses auteurs demandent de le garder
PREFIX = "search_document: "

BATCH_SIZE = 8   # textes calculés en même temps : peu, pour tenir dans la mémoire de la carte graphique


# --- Textes ----------------------------------------------------------------------
def load_lyrics():
    """Les paroles de chaque morceau de la table commune (texte vide pour un instrumental)."""
    check_file(config.LYRICS_CLEAN_PATH, "p4_common_dataset/lyrics_clean.py")
    common = pd.read_csv(config.COMMON_PATH, usecols=["track_id"])
    lyrics = pd.read_parquet(config.LYRICS_CLEAN_PATH, columns=["track_id", "lyrics_clean"])
    return common.merge(lyrics, on="track_id", how="left", validate="one_to_one")


def load_biographies():
    """La biographie de chaque artiste de la table commune : une ligne par artiste."""
    artists = pd.read_csv(config.COMMON_PATH, usecols=["main_artist"]).drop_duplicates().sort_values("main_artist")
    wikipedia = pd.read_csv(config.WIKIPEDIA_ARTISTS_PATH, usecols=["main_artist", "biography"])
    return artists.merge(wikipedia, on="main_artist", how="left", validate="one_to_one")


# --- Choix du modèle -------------------------------------------------------------
def justify_model(texts):
    """Quel modèle ? On regarde quelle part des paroles chacun ignorerait."""
    rows = []
    for name, limit in TOKEN_LIMITS.items():
        # Chaque modèle a sa propre façon de couper un texte en tokens
        tokens = AutoTokenizer.from_pretrained(name)(texts.tolist(), truncation=False, verbose=False)["input_ids"]
        n_tokens = np.array([len(t) for t in tokens])
        too_many = (n_tokens - limit).clip(min=0)   # tokens au-delà de la limite
        rows.append({
            "modèle": name.split("/")[1],
            "tokens lus au maximum": limit,
            "chansons coupées": (too_many > 0).sum(),
            "% de chansons coupées": (too_many > 0).mean() * 100,
            "% du texte ignoré": too_many.sum() / n_tokens.sum() * 100,
        })
    save_table(pd.DataFrame(rows).round(1), "Texte perdu selon le modèle", config.TEXT_MINING_DIR, "bert_model_choice")


# --- Vecteurs --------------------------------------------------------------------
def save_vectors(df, key, column, path):
    """Calcule et enregistre le vecteur de chaque texte : la colonne `key`, puis une colonne par dimension.

    key : ce qui identifie une ligne (track_id ou main_artist). column : la colonne qui contient le texte.
    Un instrumental n'a pas de texte, donc pas de vecteur : ses cases restent vides (NaN)."""
    if path.exists():
        print(f"Déjà calculé : {path.relative_to(config.ROOT)} (supprime ce fichier pour le refaire)")
        return

    # truncate_dim : ne garde que les 256 premiers nombres de chaque vecteur
    model = SentenceTransformer(config.BERT_MODEL, truncate_dim=config.BERT_SIZE)
    print(f"Calcul sur : {model.device} (cuda = carte graphique, cpu = processeur)")
    if model.device.type == "cuda":
        model.half()   # nombres sur 16 bits au lieu de 32 : plus rapide, et deux fois moins de mémoire

    # normalize_embeddings : après la coupe à 256 nombres, chaque vecteur est ramené à une longueur
    # de 1, pour que tous les textes soient comparables
    texts = df.loc[df[column] != "", column]
    vectors = model.encode(texts.tolist(), prompt=PREFIX, batch_size=BATCH_SIZE,
                           normalize_embeddings=True, show_progress_bar=True)
    vectors = pd.DataFrame(vectors.astype("float32"), index=texts.index,
                           columns=[f"bert_{i}" for i in range(config.BERT_SIZE)])

    df[[key]].join(vectors).to_parquet(path, index=False)   # sans texte, la ligne garde des cases vides
    print(f"{len(df)} lignes, dont {len(texts)} avec un vecteur -> {path.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)

    print_section("Paroles")
    lyrics = load_lyrics()
    justify_model(lyrics.loc[lyrics["lyrics_clean"] != "", "lyrics_clean"])
    save_vectors(lyrics, "track_id", "lyrics_clean", config.LYRICS_BERT_PATH)

    print_section("Biographies")
    save_vectors(load_biographies(), "main_artist", "biography", config.BIOGRAPHIES_BERT_PATH)
