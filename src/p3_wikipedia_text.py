"""Expérience : Text Mining des biographies Wikipédia, sans nouvelle collecte.

Depuis la racine :
  uv run python src/p3_wikipedia_text.py --check-only
  uv run python src/p3_wikipedia_text.py

Même population, même découpage et mêmes distributions d'hyperparamètres que
la baseline. Le TF-IDF et la SVD sont appris dans le pipeline de chaque pli.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

TEXT = "wiki_biography"
PRESENT = "wiki_has_biography"
N_COMPONENTS = 24
MAX_FEATURES = 2500


class BiographyFeatures(TransformerMixin, BaseEstimator):
    """TF-IDF puis SVD, ajustés sur les biographies uniques du train du pli.

    Les répétitions d'une même biographie pour plusieurs chansons ne doivent
    pas donner artificiellement plus de poids à ce texte dans le vocabulaire.
    Les textes absents ou sans mot connu reçoivent un vecteur de zéros.
    """
    def __init__(self, n_components=N_COMPONENTS, max_features=MAX_FEATURES, random_state=42):
        self.n_components = n_components
        self.max_features = max_features
        self.random_state = random_state

    @staticmethod
    def texts(X):
        return pd.Series(np.asarray(X).reshape(-1)).fillna("").astype(str).str.strip()

    def fit(self, X, y=None):
        # Le pipeline ne fournit ici que les documents d'entraînement du pli.
        docs = self.texts(X).drop_duplicates()
        docs = docs[docs.ne("")]
        self.vectorizer_ = TfidfVectorizer(
            lowercase=True, stop_words="english", strip_accents="unicode",
            ngram_range=(1, 2), min_df=3, max_features=self.max_features,
            sublinear_tf=True, dtype=np.float32,
        )
        matrix = self.vectorizer_.fit_transform(docs)
        if min(matrix.shape) < self.n_components:
            raise ValueError("Trop peu de textes ou de termes pour les composantes SVD.")
        self.svd_ = TruncatedSVD(n_components=self.n_components, random_state=self.random_state)
        self.svd_.fit(matrix)
        return self

    def transform(self, X):
        # Calculer chaque texte distinct une seule fois, puis reproduire son
        # vecteur pour tous ses morceaux, en préservant leur ordre.
        codes, docs = pd.factorize(self.texts(X), sort=False)
        matrix = self.vectorizer_.transform(docs.tolist())
        return self.svd_.transform(matrix)[codes].astype(np.float32, copy=False)


def prepare_text(tracks, wiki):
    """Contrôler la même version des données, puis associer les biographies."""
    from p3_wikipedia import prepare_features
    # Réutilise les contrôles d'effectifs et de clés de l'expérience précédente.
    prepare_features(tracks, wiki)
    texts = wiki[["main_artist", "biography", "status"]].copy()
    texts[TEXT] = texts["biography"].fillna("").astype(str).str.strip().where(texts["status"].eq("matched"), "")
    texts[PRESENT] = texts[TEXT].ne("").astype(int)
    enriched = tracks.merge(texts[["main_artist", TEXT, PRESENT]], on="main_artist",
                            how="left", sort=False, validate="many_to_one")
    if len(enriched) != len(tracks) or not enriched["track_id"].equals(tracks["track_id"].reset_index(drop=True)):
        raise ValueError("La jointure a modifié la population ou l'ordre des morceaux.")
    if enriched[PRESENT].isna().any():
        raise ValueError("Artiste non associé à un statut de biographie.")
    return enriched


def evaluate(df, numeric, categorical, jobs, config, experiments):
    """Même recherche que Baptiste, avec un prétraitement texte dans le pipeline."""
    from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
    from sklearn.model_selection import GroupKFold, RandomizedSearchCV
    from outils.models import xgboost

    # Réutiliser exactement XGBoost et ses distributions de paramètres.
    pipeline, grid = xgboost(numeric, categorical)
    preprocessing = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("num", "passthrough", numeric),
        ("text", BiographyFeatures(random_state=config.RANDOM_STATE), TEXT),
    ], sparse_threshold=0)
    pipeline.set_params(pre=preprocessing)
    columns = categorical + numeric + [TEXT]
    X_train, X_test, y_train, y_test, groups = experiments.make_split(df, columns)
    cv = GroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    search = RandomizedSearchCV(pipeline, grid, n_iter=config.N_ITER, cv=cv,
                                scoring="neg_root_mean_squared_error", random_state=config.RANDOM_STATE,
                                n_jobs=jobs, verbose=1, error_score="raise")
    # Toutes les transformations apprises sont internes au pipeline : aucune
    # biographie du test final ni du pli de validation ne sert à ajuster TF-IDF/SVD.
    from joblib import parallel_backend
    with parallel_backend("loky", inner_max_num_threads=1):
        search.fit(X_train, y_train, groups=groups)
    best = search.best_index_
    fold_rmse = [-search.cv_results_[f"split{i}_test_score"][best] for i in range(config.CV_FOLDS)]
    pred = search.predict(X_test)
    params = {k: v.item() if hasattr(v, "item") else v for k, v in search.best_params_.items()}
    summary = pd.DataFrame([{"model": "XGBoost", "cv_rmse_mean": np.mean(fold_rmse),
                             "cv_rmse_std": np.std(fold_rmse, ddof=1),
                             "test_rmse": root_mean_squared_error(y_test, pred),
                             "test_mae": mean_absolute_error(y_test, pred),
                             "test_r2": r2_score(y_test, pred), "best_params": params}])
    predictions = pd.DataFrame({"track_id": df.loc[X_test.index, "track_id"], "y_true": y_test, "XGBoost": pred})
    fitted_text = search.best_estimator_.named_steps["pre"].named_transformers_["text"]
    details = {"text": [TEXT], "text_method": "TF-IDF + TruncatedSVD",
               "text_components": N_COMPONENTS, "max_vocabulary": MAX_FEATURES,
               "fitted_vocabulary_size": len(fitted_text.vectorizer_.vocabulary_),
               "svd_explained_variance_ratio": float(fitted_text.svd_.explained_variance_ratio_.sum()),
               "cv_fold_rmse": fold_rmse, "text_fit_scope": "unique nonempty biographies within each training fold"}
    return summary, predictions, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Contrôler les données sans entraînement.")
    parser.add_argument("--jobs", type=int, default=3, help="Nombre de recherches parallèles (défaut : 3).")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs doit être positif")
    import p3_experiments as experiments
    from outils import config
    from p3_wikipedia import check_baseline_split

    tracks = experiments.load_dataset()
    wiki = pd.read_csv(config.SCRAPED_DIR / "wikipedia" / "artists_wikipedia.csv", keep_default_na=False)
    df = prepare_text(tracks, wiki)
    base = config.FEATURE_SETS["baseline"]
    numeric = base["numeric"] + [PRESENT]
    categorical = base["categorical"].copy()
    n_test = check_baseline_split(df, categorical + numeric + [TEXT], config, experiments)
    report = {"tracks": len(df), "tracks_with_biography": int(df[PRESENT].sum()),
              "artists_with_biography": int(df.loc[df[PRESENT].eq(1), "main_artist"].nunique()),
              "distinct_nonempty_biographies": int(df.loc[df[PRESENT].eq(1), TEXT].nunique()),
              "n_test": n_test, "baseline_test_ids_and_targets_identical": True,
              "text_components_planned": N_COMPONENTS}
    out = config.RESULTS_DIR / "4_wikipedia_audit" / "text_preparation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Jointure OK : {len(df)} morceaux, {report['tracks_with_biography']} avec biographie.")
    print(f"Biographies : {report['artists_with_biography']} artistes, {report['distinct_nonempty_biographies']} textes distincts.")
    print(f"Test identique à la baseline : {n_test} morceaux. Rapport : {out}")
    if args.check_only:
        print("Contrôles terminés. Aucun entraînement lancé.")
        return
    summary, predictions, details = evaluate(df, numeric, categorical, args.jobs, config, experiments)
    # La fonction commune compte les colonnes d'entrée (5), avant encodage.
    # On corrige ensuite la description du texte, qui n'est pas une catégorie.
    name = "wikipedia_text"
    experiments.save_experiment(name, {"numeric": numeric, "categorical": categorical + [TEXT]}, summary, predictions)
    info_path = config.EXPERIMENTS_DIR / name / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info.update(details)
    info["categorical"] = categorical
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(summary.drop(columns="best_params").to_string(index=False))


if __name__ == "__main__":
    main()
