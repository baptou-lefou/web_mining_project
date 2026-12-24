"""Partie 6, script 4 sur 5 : vecteurs BERT des paroles (texte brut -> vecteur de sens).

Rôle : transformer les paroles de chaque chanson en un vecteur qui résume leur sens (exercice 8b
du cours). Le TF-IDF et Doc2Vec partent d'une liste de mots. BERT lit les phrases : le sens d'un
mot dépend des mots qui l'entourent. On utilise un modèle de type SBERT, une version de BERT
entraînée pour que deux textes de sens proche aient des vecteurs proches.

Lancement : uv run python src/p6_text_mining/lyrics_bert.py
Besoins :
  - les paroles nettoyées data/4_common_dataset/lyrics_clean.parquet, et non les lemmes : BERT a
    besoin des mots vides, de l'ordre des mots et de la ponctuation ;
  - la table commune data/4_common_dataset/common_dataset.csv ;
  - une connexion internet la 1re fois, pour télécharger le modèle (environ 600 Mo) ;
  - de préférence une carte graphique NVIDIA : elle est utilisée automatiquement. Sans elle, le
    calcul marche aussi, mais il est beaucoup plus long.

Étapes :
  1. load_lyrics() : lit les paroles de chaque morceau ;
  2. justify_model() : montre pourquoi on a besoin d'un modèle qui lit de longs textes ;
  3. save_vectors() : calcule et enregistre le vecteur de tous les morceaux.

Pas de fuite vers le test : le modèle est déjà entraîné et on ne le modifie pas. Il n'apprend rien
sur nos morceaux, donc les mêmes vecteurs servent partout, même dans une validation croisée.

Sorties :
  - data/6_text_mining/lyrics_bert.parquet : track_id + les colonnes bert_0 à bert_255
    Si ce fichier existe déjà, les vecteurs ne sont pas recalculés (le supprimer pour les refaire).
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
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section, print_table  # noqa: E402

PART_TITLE = "PARTIE 6 : BERT SUR LES PAROLES"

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

BATCH_SIZE = 8   # chansons calculées en même temps : peu, pour tenir dans la mémoire de la carte graphique


def load_lyrics():
    """Les paroles de chaque morceau de la table commune (texte vide pour un instrumental)."""
    if not config.LYRICS_CLEAN_PATH.exists():
        raise FileNotFoundError(
            f"Paroles introuvables : {config.LYRICS_CLEAN_PATH.relative_to(config.ROOT)}. "
            "Lance d'abord : uv run python src/p4_common_dataset/lyrics_clean.py"
        )
    common = pd.read_csv(config.COMMON_PATH, usecols=["track_id"])
    lyrics = pd.read_parquet(config.LYRICS_CLEAN_PATH, columns=["track_id", "lyrics_clean"])
    return common.merge(lyrics, on="track_id", how="left", validate="one_to_one")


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
    choice = pd.DataFrame(rows).round(1)

    print_table(choice.set_index("modèle"), "Texte perdu selon le modèle", decimals=1)
    choice.to_csv(config.TEXT_MINING_DIR / "bert_model_choice.csv", index=False)
    viz.render_table(choice, config.TEXT_MINING_DIR, "bert_model_choice.png")


def compute_vectors(texts, model):
    """Le vecteur de chaque texte. normalize_embeddings : après la coupe à 256 nombres, chaque
    vecteur est ramené à une longueur de 1, pour que toutes les chansons soient comparables."""
    vectors = model.encode(texts.tolist(), prompt=PREFIX, batch_size=BATCH_SIZE,
                           normalize_embeddings=True, show_progress_bar=True)
    return vectors.astype("float32")   # format de la table, même si le calcul se fait sur 16 bits


def save_vectors(df, model):
    """Calcule et enregistre les vecteurs : track_id + une colonne par dimension.

    Un instrumental n'a pas de texte, donc pas de vecteur : ses cases restent vides (NaN), comme
    pour Doc2Vec."""
    has_text = df["lyrics_clean"] != ""
    columns = [f"bert_{i}" for i in range(config.BERT_SIZE)]
    vectors = pd.DataFrame(index=df.index, columns=columns, dtype="float32")   # tableau vide
    vectors.loc[has_text] = compute_vectors(df.loc[has_text, "lyrics_clean"], model)

    # Contrôles
    print(f"Vecteurs : {vectors.shape[0]} morceaux x {vectors.shape[1]} dimensions")
    print(f"Lignes vides : {vectors.isna().all(axis=1).sum()}, dont {(~has_text).sum()} instrumentaux")

    vectors.insert(0, "track_id", df["track_id"])
    vectors.to_parquet(config.LYRICS_BERT_PATH, index=False)
    print(f"Vecteurs -> {config.LYRICS_BERT_PATH.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    print_section("Construction des vecteurs")
    config.TEXT_MINING_DIR.mkdir(parents=True, exist_ok=True)
    df = load_lyrics()

    # truncate_dim : ne garde que les 256 premiers nombres de chaque vecteur
    model = SentenceTransformer(config.BERT_MODEL, truncate_dim=config.BERT_SIZE)
    print(f"Calcul sur : {model.device} (cuda = carte graphique, cpu = processeur)")
    if model.device.type == "cuda":
        model.half()   # nombres sur 16 bits au lieu de 32 : plus rapide, et deux fois moins de mémoire

    justify_model(df.loc[df["lyrics_clean"] != "", "lyrics_clean"])

    if config.LYRICS_BERT_PATH.exists():
        print(f"Vecteurs déjà calculés : {config.LYRICS_BERT_PATH.relative_to(config.ROOT)} "
              "(supprime ce fichier pour les refaire)")
    else:
        save_vectors(df, model)
