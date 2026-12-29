"""Partie 8 : ce que chaque texte (paroles des chansons, biographies des artistes) apporte au modèle.

Lancement : uv run python src/p8_experiments/baseline_vs_texts.py   (environ 50 min)
Besoins :
  - la baseline déjà lancée (p8_experiments/baseline.py), pour ses hyperparamètres ;
  - les 10 variables des paroles data/5_features/lyrics_features.csv (partie 5) ;
  - les lemmes et les vecteurs de data/6_text_mining/ (partie 6).

Le principe : un texte peut devenir des colonnes de plusieurs façons, plus ou moins nombreuses.
  1. On essaie plusieurs versions de chaque texte (VERSIONS), sur les 5 plis seulement ;
  2. on garde la meilleure : la plus petite RMSE de validation croisée avec les 10 variables, car c'est le
     modèle final. Le test ne sert jamais à choisir ;
  3. on compare les meilleures versions entre elles, sur les 5 plis puis sur le test : c'est le résumé.
Chaque texte est ajouté à la baseline, puis à la baseline + les 10 variables, et comparé au même modèle sans
texte : l'écart vient donc du texte, et de rien d'autre.

Étapes :
  1. load_texts() : lit la table commune, et les vecteurs déjà calculés par la partie 6 ;
  2. add_tfidf(), add_svd(), add_doc2vec() et reduce_with_pca() : calculent les autres colonnes ;
  3. train_and_score() et evaluate() : mesurent un texte, sur chaque pli ;
  4. evaluate_versions() : essaie les versions de chaque texte ;
  5. choose_texts() : les textes du résumé, avec la meilleure version de chacun ;
  6. build_table() : les deux tableaux de résultats.

Protocole : celui de baseline.py. XGBoost avec les hyperparamètres de la baseline (aucune recherche),
mêmes morceaux, même test, mêmes 5 plis groupés par artiste.

Pas de fuite : tout ce qui apprend sur les chansons (TF-IDF, SVD, Doc2Vec, PCA) est réappris à chaque fois,
sur les morceaux d'entraînement seulement. Les vecteurs de BERT, eux, peuvent être relus :
  - BERT est déjà entraîné et on ne le modifie pas : le vecteur d'un texte ne dépend que de ce texte ;
  - BERT fine-tuné : chaque chanson a été prédite par un BERT qui ne l'a jamais vue. C'est le
    cross-fitting (voir p6_text_mining/lyrics_bert_finetuned.py).

Sorties dans results/8_experiments/baseline_vs_texts/ :
  fold_scores.csv   les scores de chaque modèle sur chaque pli, puis sur le test pour ceux du résumé
  versions.csv      toutes les versions essayées, en validation croisée (+ image)
  summary.csv       le résumé : la meilleure version de chaque texte, avec le test (+ image)
  figures/          le résumé (texts_rmse), l'évolution de chaque texte (tfidf_sizes, doc2vec_sizes,
                    bert_lyrics, bert_biography) et les composantes de la PCA (pca_components)
interpretation.md (même dossier) est écrit à la main à partir de ces tableaux : à relire si on relance.
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA, TruncatedSVD

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from outils.evaluation import FOLDS, fit_and_score, load_table, make_pairs  # noqa: E402
from outils.files import check_file, save_table  # noqa: E402
from p6_text_mining.lyrics_doc2vec import compute_vectors, learn_doc2vec  # noqa: E402
from p6_text_mining.lyrics_tfidf import compute_tfidf, learn_tfidf  # noqa: E402

PART_TITLE = "PARTIE 8 : BASELINE + TEXTES"
OUT_DIR = config.EXPERIMENTS_DIR / "baseline_vs_texts"
SCORES_PATH = OUT_DIR / "fold_scores.csv"

# Les tailles à essayer. Aucune formule ne donne la meilleure : on part de 100, on divise environ par 2, et on
# s'arrête quand l'erreur remonte deux fois de suite (une seule hausse peut être due au hasard).
#   - 100 : la valeur conseillée par scikit-learn pour une SVD sur du texte, et le défaut de gensim pour Doc2Vec.
#   - Diviser par 2 plutôt qu'avancer d'un pas fixe : passer de 100 à 95 colonnes ne change presque rien,
#     alors que passer de 12 à 6 retire la moitié de l'information.
SIZES = [100, 50, 25, 12, 6, 3, 2]

# Pourquoi réduire ? Moins de colonnes = moins de risques que XGBoost apprenne par cœur. Chaque texte a sa façon :
#   - TF-IDF : une SVD résume les 1 000 mots. C'est presque une PCA, mais elle ne centre pas les données : un
#     zéro veut toujours dire « ce mot est absent » ;
#   - Doc2Vec : sa taille se choisit avant l'apprentissage, donc on lui demande directement un petit vecteur ;
#   - BERT : sa taille est fixée d'avance. Une PCA garde les premières composantes, jusqu'à conserver 90 % ou
#     80 % de la variance : des seuils courants, mais aucun n'est « le bon » ;
#   - BERT fine-tuné : il n'a qu'une colonne, il n'y a rien à réduire.
PCA_SHARES = [0.90, 0.80]

# Les versions de chaque texte, de la plus grande à la plus petite : leur nom -> d'où viennent leurs colonnes, et
# combien on en garde (un nombre de colonnes pour la SVD et Doc2Vec, une part de variance pour BERT, None : toutes)
VERSIONS = {
    "TF-IDF": {"TF-IDF (1 000 mots)": [("tfidf", None)],
               **{f"TF-IDF (SVD, {size} colonnes)": [("svd", size)] for size in SIZES}},
    "Doc2Vec": {f"Doc2Vec ({size} colonnes)": [("doc2vec", size)] for size in SIZES},
    "BERT paroles": {"BERT paroles (256 nombres)": [("bert", None)],
                     **{f"BERT paroles (PCA {share:.0%})": [("bert", share)] for share in PCA_SHARES}},
    "BERT paroles fine-tuné": {"BERT paroles fine-tuné": [("bert_finetuned", None)]},
    "BERT biographie": {"BERT biographie (256 nombres)": [("biographie", None)],
                        **{f"BERT biographie (PCA {share:.0%})": [("biographie", share)] for share in PCA_SHARES}},
}

# Le résumé essaie aussi les paroles et la biographie ensemble, avec la meilleure version de chacune
COMBINATIONS = [("Doc2Vec", "BERT biographie"), ("BERT paroles fine-tuné", "BERT biographie")]

# L'autre variante de Doc2Vec, avec la même taille : elle sert seulement à vérifier que la nôtre fait mieux
PV_DM = "Doc2Vec PV-DM (6 colonnes)"

# Les deux modèles de chaque texte : leur nom -> les variables ajoutées à la baseline, en plus du texte
MODELS = {"baseline": [], "+ 10 var.": config.LYRICS_FEATURES}
FINAL_MODEL = "+ 10 var."   # celui qui décide de la meilleure version

# Les colonnes déjà calculées par la partie 6 : il n'y a qu'à les relire
SAVED_COLUMNS = {
    "bert": [f"bert_{i}" for i in range(config.BERT_SIZE)],
    "bert_finetuned": ["bert_finetuned"],
    "biographie": [f"biographie_{i}" for i in range(config.BERT_SIZE)],
}


# --- 1. Données ------------------------------------------------------------------
def load_texts():
    """La table commune et les 10 variables, avec les lemmes et les vecteurs calculés par la partie 6."""
    df = load_table()
    for path, script in [(config.LYRICS_LEMMAS_PATH, "lyrics_preprocessing.py"),
                         (config.LYRICS_BERT_PATH, "bert_vectors.py"),
                         (config.LYRICS_BERT_FINETUNED_PATH, "lyrics_bert_finetuned.py")]:
        check_file(path, f"p6_text_mining/{script}")
        df = df.merge(pd.read_parquet(path), on="track_id", how="left", validate="one_to_one")
    if (df["bert"] == 0).any():   # numéro du BERT qui a prédit la chanson, 0 : pas encore prédite
        raise ValueError("Le fine-tuning n'est pas terminé : relance p6_text_mining/lyrics_bert_finetuned.py")

    # Toutes les chansons d'un artiste reçoivent la même biographie. Ses colonnes sont renommées : dans son
    # fichier, elles s'appellent bert_0, bert_1..., comme celles des paroles
    check_file(config.BIOGRAPHIES_BERT_PATH, "p6_text_mining/bert_vectors.py")
    biographies = pd.read_parquet(config.BIOGRAPHIES_BERT_PATH)
    biographies.columns = ["main_artist"] + SAVED_COLUMNS["biographie"]
    return df.merge(biographies, on="main_artist", how="left", validate="many_to_one")


# --- 2. Les colonnes à calculer --------------------------------------------------
# Les quatre fonctions font la même chose : apprendre sur `train`, ajouter leurs colonnes aux deux tables,
# puis renvoyer les tables et le nom des nouvelles colonnes.
def add_tfidf(train, evaluated):
    """Ajoute une colonne tfidf_<mot> par mot. Un instrumental a des cases vides."""
    vocabulary, idf = learn_tfidf(train.loc[train["lemmas"] != "", "lemmas"])

    tables = []
    for df in [train, evaluated]:
        weights = compute_tfidf(vocabulary, idf, df["lemmas"])
        tables.append(df.join(weights))
    return tables[0], tables[1], list(weights.columns)


def add_svd(train, evaluated, size):
    """Résume les 1 000 mots du TF-IDF en `size` colonnes, avec une SVD (aussi appelée LSA) : les mots qui
    apparaissent dans les mêmes chansons sont regroupés. Un instrumental a des cases vides."""
    train, evaluated, words = add_tfidf(train, evaluated)
    svd = TruncatedSVD(n_components=size, random_state=config.RANDOM_STATE).fit(train[words].dropna())
    columns = [f"svd_{i}" for i in range(size)]

    tables = []
    for df in [train, evaluated]:
        sung = df[df["lemmas"] != ""]
        reduced = pd.DataFrame(svd.transform(sung[words]), columns=columns, index=sung.index)
        tables.append(df.drop(columns=words).join(reduced))
    return tables[0], tables[1], columns


def add_doc2vec(train, evaluated, size, dm=0):
    """Ajoute `size` colonnes doc2vec_<n>. Un instrumental a des cases vides."""
    model = learn_doc2vec(train.loc[train["lemmas"] != "", "lemmas"], size, dm)
    columns = [f"doc2vec_{i}" for i in range(size)]

    tables = []
    for df in [train, evaluated]:
        sung = df[df["lemmas"] != ""]
        vectors = pd.DataFrame(compute_vectors(model, sung["lemmas"]), columns=columns, index=sung.index)
        tables.append(df.join(vectors))
    return tables[0], tables[1], columns


def reduce_with_pca(train, evaluated, columns, share):
    """Résume un vecteur (`columns`) en moins de colonnes, qui gardent la part `share` de la variance.

    Chaque texte compte une fois (drop_duplicates) : sinon, la biographie d'un artiste compterait autant
    de fois qu'il a de chansons. Pas de standardisation : les nombres d'un vecteur sont de même nature."""
    texts = train[columns].dropna().drop_duplicates().astype("float64")   # nombres plus précis : même résultat sur tout ordinateur
    pca = PCA(n_components=share).fit(texts)
    components = [f"pca_{column}" for column in columns[:pca.n_components_]]   # bert_0 -> pca_bert_0

    tables = []
    for df in [train, evaluated]:
        with_text = df[df[columns[0]].notna()]   # un instrumental n'a pas de vecteur : ses cases restent vides
        reduced = pd.DataFrame(pca.transform(with_text[columns]), columns=components, index=with_text.index)
        tables.append(df.join(reduced))
    return tables[0], tables[1], components


# --- 3. Évaluation ---------------------------------------------------------------
def train_and_score(text, sources, fold, train, evaluated):
    """Prépare les colonnes d'un texte, puis entraîne ses deux modèles et les mesure sur `evaluated`."""
    text_columns = []
    for source, size in sources:
        if source == "tfidf":
            train, evaluated, columns = add_tfidf(train, evaluated)
        elif source == "svd":
            train, evaluated, columns = add_svd(train, evaluated, size)
        elif source == "doc2vec":
            train, evaluated, columns = add_doc2vec(train, evaluated, size)
        elif source == "doc2vec_dm":
            train, evaluated, columns = add_doc2vec(train, evaluated, size, dm=1)
        else:
            columns = SAVED_COLUMNS[source]
            if size is not None:   # BERT : la part de la variance à garder
                train, evaluated, columns = reduce_with_pca(train, evaluated, columns, size)
        text_columns += columns

    return [{"text": text, "model": model, **fit_and_score(train, evaluated, variables + text_columns), "fold": fold}
            for model, variables in MODELS.items()]


def evaluate(scores, text, sources, pairs):
    """Mesure un texte sur chaque couple de `pairs`, et ajoute ses lignes à fold_scores.csv.

    Les scores déjà dans ce fichier ne sont pas refaits : pour tout refaire, il faut le supprimer."""
    done = scores.loc[scores["text"] == text, "fold"].tolist()
    missing = {fold: pair for fold, pair in pairs.items() if fold not in done}
    if not missing:
        print(f"{text} : déjà fait")
        return scores

    # 6 calculs à la fois. Seulement 3 pour le TF-IDF : ses 1 000 colonnes satureraient la mémoire
    n_jobs = 3 if text.startswith("TF-IDF") else 6
    results = Parallel(n_jobs=n_jobs)(delayed(train_and_score)(text, sources, fold, *pair) for fold, pair in missing.items())
    scores = pd.concat([scores, *[pd.DataFrame(rows) for rows in results]], ignore_index=True)
    scores.to_csv(SCORES_PATH, index=False)
    print(f"{text} : mesuré ({', '.join(missing)})", flush=True)
    return scores


def cv_rmse(scores, texts):
    """La RMSE moyenne des 5 plis : une ligne par texte, une colonne par modèle."""
    folds = scores[scores["fold"] != "test"]
    table = folds.pivot_table(index="text", columns="model", values="rmse")
    return table.loc[[text for text in texts if text in table.index]]   # les textes déjà mesurés, dans l'ordre


def rose_twice(errors):
    """Vrai si l'erreur vient de remonter deux fois de suite."""
    changes = errors.diff().tail(2)   # l'écart de chacune des deux dernières versions avec la précédente
    return len(errors) >= 3 and (changes > 0).all()


def evaluate_versions(scores, pairs):
    """Essaie les versions de chaque texte, jusqu'à ce que l'erreur du modèle final remonte deux fois de suite."""
    for name, versions in VERSIONS.items():
        tested = []
        for text, sources in versions.items():
            scores = evaluate(scores, text, sources, pairs)
            tested.append(text)
            if rose_twice(cv_rmse(scores, tested)[FINAL_MODEL]):
                print(f"{name} : l'erreur est remontée deux fois de suite, on s'arrête")
                break
    return scores


# --- 4. Le résumé ----------------------------------------------------------------
def choose_texts(scores):
    """Les textes du résumé : la meilleure version de chacun, puis les paroles et la biographie ensemble."""
    best = {name: cv_rmse(scores, versions)[FINAL_MODEL].idxmin() for name, versions in VERSIONS.items()}

    texts = {"sans texte": []}
    for name, text in best.items():
        texts[text] = VERSIONS[name][text]
    for lyrics, biography in COMBINATIONS:
        texts[f"{best[lyrics]} + {best[biography]}"] = texts[best[lyrics]] + texts[best[biography]]
    return best, texts


def build_table(scores, texts, with_test):
    """Une ligne par texte, sans puis avec les 10 variables. « plis » = sur combien des 5 plis l'erreur est plus
    petite qu'avec le même modèle sans texte. with_test : ajoute le nombre de colonnes et les scores du test."""
    table = pd.DataFrame(index=pd.Index(texts, name="texte ajouté"))
    test = scores[scores["fold"] == "test"].set_index("text")
    if with_test:
        n_features = test.loc[test["model"] == "baseline", "n_features"]
        table["colonnes"] = n_features - n_features["sans texte"]

    for model in MODELS:
        folds = scores[(scores["model"] == model) & (scores["fold"] != "test")]
        folds = folds.pivot(index="text", columns="fold", values="rmse").loc[list(texts)]
        table[f"{model} : RMSE CV"] = folds.mean(axis=1)
        table[f"{model} : écart-type"] = folds.std(axis=1)   # de combien la RMSE change d'un pli à l'autre
        table[f"{model} : plis"] = [f"{n} sur 5" for n in (folds < folds.loc["sans texte"]).sum(axis=1)]
        table.loc["sans texte", f"{model} : plis"] = "–"   # rien à comparer : c'est la référence
        if with_test:
            table[f"{model} : RMSE test"] = test.loc[test["model"] == model, "rmse"]
            table[f"{model} : R² test"] = test.loc[test["model"] == model, "r2"]
    return table.reset_index()


# --- 5. Figures ------------------------------------------------------------------
def make_figures(df, scores, summary, best):
    out_dir = OUT_DIR / "figures"
    viz.plot_texts_rmse(summary, out_dir)

    # L'évolution de chaque texte. Le BERT fine-tuné est sur la figure de BERT paroles, mais à part
    reference = cv_rmse(scores, ["sans texte"])
    finetuned = cv_rmse(scores, VERSIONS["BERT paroles fine-tuné"])
    for name, filename, apart in [("TF-IDF", "tfidf_sizes.png", None), ("Doc2Vec", "doc2vec_sizes.png", None),
                                  ("BERT paroles", "bert_lyrics.png", finetuned), ("BERT biographie", "bert_biography.png", None)]:
        viz.plot_versions(cv_rmse(scores, VERSIONS[name]), reference, best[name], name, filename, out_dir, apart)

    # Combien de composantes la PCA garde-t-elle ? C'est la PCA du modèle final, apprise sur tout le train
    train = df[df["split"] == "train"]
    variances = {}
    for name, source in [("BERT paroles", "bert"), ("BERT biographie", "biographie")]:
        texts = train[SAVED_COLUMNS[source]].dropna().drop_duplicates().astype("float64")   # comme dans reduce_with_pca()
        pca = PCA().fit(texts)
        variances[name] = pca.explained_variance_ratio_.cumsum()     # avec 1 composante, puis 2, puis 3...
    viz.plot_pca_components(variances, PCA_SHARES, out_dir)


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_texts()
    pairs = dict(zip(FOLDS, make_pairs(df)))   # nom du pli -> (morceaux d'entraînement, morceaux évalués)
    folds = {fold: pair for fold, pair in pairs.items() if fold != "test"}
    scores = (pd.read_csv(SCORES_PATH, dtype={"fold": str}) if SCORES_PATH.exists()
              else pd.DataFrame(columns=["text", "model", "fold"]))

    print_section("Les versions de chaque texte (validation croisée)")
    scores = evaluate(scores, "sans texte", [], folds)
    scores = evaluate_versions(scores, folds)
    scores = evaluate(scores, PV_DM, [("doc2vec_dm", 6)], folds)

    print_section("La meilleure version de chaque texte (validation croisée et test)")
    best, texts = choose_texts(scores)
    for text, sources in texts.items():
        scores = evaluate(scores, text, sources, pairs)

    print_section("Résultats")
    measured = [text for versions in VERSIONS.values() for text in cv_rmse(scores, versions).index]
    save_table(build_table(scores, ["sans texte"] + measured + [PV_DM], with_test=False),
               "Toutes les versions essayées (RMSE : plus bas = mieux)", OUT_DIR, "versions", decimals=4)
    summary = build_table(scores, list(texts), with_test=True)
    save_table(summary, "Ce que chaque texte apporte, dans sa meilleure version (RMSE : plus bas = mieux)", OUT_DIR,
               "summary", decimals=4, row_height=1.8)
    make_figures(df, scores, summary, best)
