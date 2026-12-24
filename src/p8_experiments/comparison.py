"""Partie 8 : protocole commun aux expériences de text mining (paroles et biographies).

Rôle : évaluer le TF-IDF, Doc2Vec, BERT et les biographies exactement de la même façon. Chacun de
leurs scripts baseline_vs_... ne contient que ce qui lui est propre : comment il obtient ses variables.
Le reste est ici.
Ce fichier ne se lance pas seul.

La lettre d'un modèle dit ce qu'il contient :
  A : la baseline                         C : la baseline + un texte
  B : la baseline + les 12 variables      D : la baseline + les 12 variables + un texte

Étapes :
  1. make_pairs() : découpe les morceaux en 5 plis, plus le test ;
  2. reduce_with_pca() : remplace un vecteur par moins de colonnes (essais avec PCA seulement) ;
     plot_pca() : montre combien de colonnes la PCA garde ;
  3. fit_and_score() : entraîne XGBoost, puis le mesure sur des morceaux jamais vus ;
     score_text() : fait les deux modèles d'un même texte, C puis D ;
  4. compare_models() : calcule le gain de chaque modèle par rapport à son modèle de référence ;
  5. save_comparison() : enregistre et affiche les résultats.
"""
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

from outils import config, viz
from outils.display import print_section, print_table
from p8_experiments.baseline_vs_lyrics_features import METRICS, build_model, gain


# --- Évaluation ------------------------------------------------------------------
def make_pairs(df):
    """Les 6 couples (morceaux d'entraînement, morceaux évalués) : les 5 plis du train, puis le test."""
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]

    # Les mêmes plis que les autres expériences, groupés par artiste
    folds = GroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    pairs = [(train.iloc[fit_rows], train.iloc[valid_rows])
             for fit_rows, valid_rows in folds.split(train, groups=train[config.GROUP_COLUMN])]
    # Mesure finale : on réapprend sur tout le train, et le test ne sert qu'une fois
    return pairs + [(train, test)]


def reduce_with_pca(train, evaluated, columns, share):
    """Résume un vecteur (`columns`) en moins de colonnes, avec une PCA qui garde la part `share` de
    la variance (0.9 = 90 %). Renvoie les deux tables complétées et le nom des nouvelles colonnes.

    La PCA apprend sur les morceaux d'entraînement seulement : elle est donc réapprise dans chaque pli.
    Chaque texte compte une fois : sinon, la biographie d'un artiste compterait autant de fois qu'il
    a de chansons. Pas de standardisation : les nombres d'un vecteur sont tous de même nature."""
    pca = PCA(n_components=share).fit(train[columns].dropna().drop_duplicates())
    components = [f"pca_{column}" for column in columns[:pca.n_components_]]   # bert_0 -> pca_bert_0

    tables = []
    for df in [train, evaluated]:
        with_text = df[df[columns[0]].notna()]   # un instrumental n'a pas de vecteur
        reduced = pd.DataFrame(pca.transform(with_text[columns]), columns=components, index=with_text.index)
        tables.append(df.join(reduced))          # les cases d'un instrumental restent vides
    return tables[0], tables[1], components


def plot_pca(train, vectors, out_dir):
    """Figure : combien de colonnes la PCA garde-t-elle à chaque seuil de config.PCA_SHARES ?

    vectors : le nom de chaque vecteur -> ses colonnes dans `train`. La PCA apprend sur les mêmes
    lignes que dans reduce_with_pca()."""
    variances = {}
    for name, columns in vectors.items():
        pca = PCA().fit(train[columns].dropna().drop_duplicates())
        variances[name] = pca.explained_variance_ratio_.cumsum()   # avec 1 composante, puis 2, puis 3…
    viz.plot_pca_components(variances, config.PCA_SHARES, out_dir / "figures")


def fit_and_score(train, evaluated, extra_features):
    """Entraîne XGBoost sur `train` (baseline + extra_features), et le mesure sur `evaluated`.

    Les hyperparamètres sont ceux de la baseline. Le modèle utilise un seul cœur, comme dans les
    autres expériences : avec plusieurs, XGBoost donne des scores légèrement différents."""
    pipeline, features = build_model(extra_features)
    y_pred = pipeline.fit(train[features], train[config.TARGET]).predict(evaluated[features])

    y_true = evaluated[config.TARGET]
    return {
        "n_features": len(features),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def model_names(text):
    """Les noms des deux modèles d'un texte : C sans les 12 variables des paroles, D avec."""
    return f"C. Baseline + {text}", f"D. Baseline + 12 variables + {text}"


def score_text(text, train, evaluated, columns):
    """Entraîne et mesure les deux modèles d'un texte, dont les variables sont les colonnes `columns`."""
    name_c, name_d = model_names(text)
    return {
        name_c: fit_and_score(train, evaluated, columns),
        name_d: fit_and_score(train, evaluated, config.LYRICS_FEATURES + columns),
    }


# --- Comparaison -----------------------------------------------------------------
def load_saved_scores(names, experiments):
    """Relit les scores des modèles `names` dans les dossiers d'autres expériences, sans les réentraîner."""
    folders = [config.EXPERIMENTS_DIR / experiment for experiment in experiments]
    fold_scores = pd.concat([pd.read_csv(folder / "fold_scores.csv") for folder in folders])
    performances = pd.concat([pd.read_csv(folder / "performances.csv") for folder in folders])

    # Un même modèle (A ou B, par exemple) est dans plusieurs dossiers : on le garde une seule fois
    fold_scores = fold_scores[fold_scores["model"].isin(names)].drop_duplicates(["model", "fold"])
    performances = performances[performances["model"].isin(names)].drop_duplicates("model").set_index("model")
    missing = set(names) - set(performances.index)
    if missing:
        raise ValueError(f"Modèles pas encore mesurés : {sorted(missing)}. Lance d'abord leur expérience.")

    test_scores = performances.rename(columns={f"test_{metric}": metric for metric in METRICS})
    return fold_scores[["model", "fold"] + METRICS], test_scores[["n_features"] + METRICS].to_dict("index")


def compare_models(fold_scores, test_scores, references):
    """Une ligne par modèle : moyenne et écart-type en CV, test, et gain par rapport à son modèle
    de référence (positif = mieux), mesuré pli par pli sur les mêmes morceaux."""
    rows = []
    for name, reference in references.items():
        folds = fold_scores[fold_scores["model"] == name].set_index("fold")
        row = {"model": name, "reference": reference, "n_features": test_scores[name]["n_features"]}
        for metric in METRICS:
            row[f"cv_{metric}_mean"] = folds[metric].mean()
            row[f"cv_{metric}_std"] = folds[metric].std(ddof=1)
            row[f"test_{metric}"] = test_scores[name][metric]
            if reference:  # aucune référence pour la baseline
                reference_folds = fold_scores[fold_scores["model"] == reference].set_index("fold")
                gains = gain(metric, reference_folds[metric], folds[metric])
                row[f"gain_cv_{metric}"] = gains.mean()
                row[f"folds_improved_{metric}"] = (gains > 0).sum()
                row[f"gain_test_{metric}"] = gain(metric, test_scores[reference][metric], test_scores[name][metric])
        rows.append(row)
    return pd.DataFrame(rows)


def save_comparison(scores, references, out_dir, saved_in=("baseline_vs_lyrics_features",)):
    """Compare les nouveaux modèles à ceux déjà mesurés, puis enregistre les tableaux et la figure.

    scores : un dictionnaire {modèle: ses mesures} par couple de make_pairs(), le test en dernier.
    references : modèle -> modèle de référence. Ceux qui ne sont pas dans `scores` sont relus.
    saved_in : les expériences où les relire."""
    references = dict(sorted(references.items(), key=lambda item: item[0][0]))   # par lettre : A, B, les C, les D

    fold_scores, test_scores = load_saved_scores([name for name in references if name not in scores[0]], saved_in)
    new_folds = pd.DataFrame([{"model": name, "fold": fold, **scores[fold - 1][name]}
                              for name in scores[0] for fold in range(1, config.CV_FOLDS + 1)])
    fold_scores = pd.concat([fold_scores, new_folds[fold_scores.columns]], ignore_index=True)
    performances = compare_models(fold_scores, test_scores | scores[-1], references)

    out_dir.mkdir(parents=True, exist_ok=True)
    performances.to_csv(out_dir / "performances.csv", index=False)
    fold_scores.to_csv(out_dir / "fold_scores.csv", index=False)
    viz.plot_models_rmse(performances, out_dir / "figures")

    print_section("Résultats")
    shown = performances.set_index("model")
    print_table(shown[["n_features", "cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_r2_mean", "test_rmse", "test_mae", "test_r2"]],
                "Performances (CV sur le train, puis test)", decimals=4)
    print_table(shown[["reference", "gain_cv_rmse", "folds_improved_rmse", "gain_cv_mae", "gain_cv_r2",
                       "gain_test_rmse", "gain_test_mae", "gain_test_r2"]].iloc[1:].astype({"folds_improved_rmse": int}),
                "Gains par rapport au modèle de référence (positif = mieux)", decimals=5)
    print(f"\nRésultats -> {out_dir.relative_to(config.ROOT)}")
