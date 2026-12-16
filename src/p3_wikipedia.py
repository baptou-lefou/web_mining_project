"""Expérience : apport des métadonnées Wikipédia à la danceability.

Depuis la racine du projet :
  uv run python src/p3_wikipedia.py --check-only
  uv run python src/p3_wikipedia.py

Réutilise le protocole et le modèle XGBoost de p3_experiments.py sans modifier
la baseline ni les données nettoyées. Aucune nouvelle requête Internet.
"""
import argparse
import json

import pandas as pd

# Dictionnaire fixé avant l'évaluation : une famille musicale peut coexister
# avec d'autres. Les genres Wikipédia sont des textes, pas une liste structurée.
GENRES = {
    "pop": r"\bpop\b|\bk-pop\b|\bj-pop\b|\b(?:canto|mando)pop\b",
    "rock": r"\brock\b|\brockabilly\b|\bpunk\b",
    "electronic": r"\belectronic\b|\bedm\b|\btechno\b|\bhouse\b|\btrance\b|\bsynth[- ]?pop\b|\bdubstep\b|\belectro\b",
    "hiphop": r"\bhip[- ]?hop\b|\brap\b|\btrap\b",
    "dance": r"\bdance\b|\bdisco\b|\bdancehall\b",
    "jazz": r"\bjazz\b|\bbebop\b|\bswing\b",
    "classical": r"\bclassical\b|\bopera\b|\bbaroque\b|\bchamber music\b",
    "country": r"\bcountry\b|\bbluegrass\b|\bhonky[- ]tonk\b",
    "folk": r"\bfolk\b|\btraditional music\b",
    "metal": r"\bmetal\b|\bmetalcore\b",
    "soul_funk": r"\bsoul\b|\bfunk\b|\br\s*&\s*b\b|\brhythm and blues\b",
    "reggae": r"\breggae\b|\bska\b|\bdub\b",
    "latin": r"\blatin\b|\bsalsa\b|\bbachata\b|\breggaeton\b|\bsamba\b|\btango\b|\bcumbia\b|\bbossa nova\b",
    "blues": r"\bblues\b",
    "gospel": r"\bgospel\b|\bworship\b|\bchristian music\b",
    "ambient": r"\bambient\b|\bnew age\b|\bdrone\b",
    "soundtrack": r"\bfilm (?:score|songs?|music)\b|\bsoundtrack\b|\bbollywood\b",
}
INSTRUMENTS = {
    "vocals": r"\bvocals?\b|\bvoice\b|\bsinging\b",
    "guitar": r"\bguitars?\b",
    "bass": r"\bbass\b",
    "keys": r"\bkeyboards?\b|\bpiano\b|\bsynthesi[sz]ers?\b|\borgan\b",
    "percussion": r"\bdrums?\b|\bpercussion\b",
    "strings": r"\bviolin\b|\bviola\b|\bcello\b|\bharp\b",
    "winds": r"\bsaxophone\b|\btrumpet\b|\bflute\b|\bclarinet\b|\btrombone\b",
    "electronic": r"\bturntables?\b|\bsamplers?\b|\bdrum machines?\b|\bsynthesi[sz]ers?\b",
}


def add_indicators(features, wiki, field, patterns, matched):
    """1 = mot détecté, 0 = mot non détecté, NaN = rubrique inconnue.

    Une absence de mot n'est pas une preuve d'absence réelle du genre/instrument.
    Aucun vocabulaire n'est appris à partir de la population de test.
    """
    values = wiki[field].fillna("").astype(str).str.strip()
    known = matched & values.ne("")
    features[f"wiki_has_{field}"] = known.astype(int)
    for name, pattern in patterns.items():
        features[f"wiki_{field}_{name}"] = (
            values.str.contains(pattern, case=False, regex=True, na=False)
            .astype(float).where(known)
        )


def prepare_features(tracks, wiki):
    """Une ligne par artiste Wikipédia, puis jointure gauche sur main_artist."""
    if tracks["track_id"].duplicated().any() or tracks["main_artist"].isna().any():
        raise ValueError("Table Spotify invalide : identifiants dupliqués ou artiste absent.")
    if wiki["main_artist"].duplicated().any() or wiki["main_artist"].isna().any():
        raise ValueError("Table Wikipédia invalide : clé artiste non unique ou absente.")
    if not wiki["status"].isin(["matched", "unmatched"]).all():
        raise ValueError("Statut Wikipédia inattendu.")

    # Vérifier que le scraping porte exactement sur la même version du dataset.
    counts = tracks.groupby("main_artist", sort=False).size()
    scraped_counts = pd.to_numeric(wiki.set_index("main_artist")["n_tracks"], errors="raise")
    if set(counts.index) != set(scraped_counts.index) or not (
        counts == scraped_counts.reindex(counts.index)
    ).all():
        raise ValueError("Les artistes ou nombres de chansons diffèrent du scraping. Vérifier la version du dataset.")

    matched = wiki["status"].eq("matched")
    features = wiki[["main_artist"]].copy()
    features["wiki_matched"] = matched.astype(int)
    features["wiki_start_year"] = pd.to_numeric(wiki["start_year"], errors="coerce").where(matched)
    add_indicators(features, wiki, "genres", GENRES, matched)
    add_indicators(features, wiki, "instruments", INSTRUMENTS, matched)

    # Origines et labels restent du texte hétérogène. On encode seulement leur
    # disponibilité à ce stade, sans créer des milliers de catégories uniques.
    for field in ("origin", "labels", "occupations"):
        features[f"wiki_has_{field}"] = (
            matched & wiki[field].fillna("").astype(str).str.strip().ne("")
        ).astype(int)

    # Ne jamais ajouter le nom, l'URL, le nombre de chansons, la cible moyenne
    # ou le nombre de liens aux variables explicatives de cette expérience.
    numeric = [col for col in features if col != "main_artist"]
    enriched = tracks.merge(features, on="main_artist", how="left", sort=False, validate="many_to_one")
    if len(enriched) != len(tracks) or not enriched["track_id"].reset_index(drop=True).equals(tracks["track_id"].reset_index(drop=True)):
        raise ValueError("La jointure a modifié la population ou l'ordre des morceaux.")
    if enriched["wiki_matched"].isna().any():
        raise ValueError("La jointure n'a pas associé tous les artistes à un statut.")
    return enriched, numeric


def check_baseline_split(enriched, feature_names, config, experiments):
    """Vérifier les identifiants ET les valeurs cibles du test de Baptiste."""
    _, x_test, _, y_test, groups_train = experiments.make_split(enriched, feature_names)
    groups_test = enriched.loc[x_test.index, config.GROUP_COLUMN]
    if set(groups_train) & set(groups_test):
        raise ValueError("Des artistes principaux sont communs au train et au test.")
    path = config.EXPERIMENTS_DIR / "baseline" / "predictions.csv"
    baseline = pd.read_csv(path, dtype={"track_id": str})
    actual = pd.DataFrame({"track_id": enriched.loc[x_test.index, "track_id"].astype(str), "y_true": y_test}).reset_index(drop=True)
    if not actual["track_id"].equals(baseline["track_id"].reset_index(drop=True)):
        raise ValueError("Les identifiants du test diffèrent de la baseline : comparaison interrompue.")
    if not (actual["y_true"] - baseline["y_true"]).abs().le(1e-10).all():
        raise ValueError("Les cibles du test diffèrent de la baseline.")
    return len(x_test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Contrôler la jointure et le test sans entraîner le modèle.")
    args = parser.parse_args()

    # Imports locaux : la préparation peut être testée indépendamment du ML.
    import p3_experiments as experiments
    from outils import config
    from outils.models import xgboost

    tracks = experiments.load_dataset()
    wiki = pd.read_csv(config.SCRAPED_DIR / "wikipedia" / "artists_wikipedia.csv", keep_default_na=False)
    enriched, wiki_numeric = prepare_features(tracks, wiki)
    base = config.FEATURE_SETS["baseline"]
    feature_set = {"numeric": base["numeric"] + wiki_numeric, "categorical": base["categorical"].copy()}
    features = feature_set["categorical"] + feature_set["numeric"]
    n_test = check_baseline_split(enriched, features, config, experiments)

    report = {
        "tracks": len(enriched), "artists": int(enriched["main_artist"].nunique()),
        "tracks_matched": int(enriched["wiki_matched"].sum()),
        "wiki_features": wiki_numeric, "n_test": n_test,
        "baseline_test_ids_and_targets_identical": True,
        "feature_non_missing_tracks": {col: int(enriched[col].notna().sum()) for col in wiki_numeric},
    }
    out = config.RESULTS_DIR / "4_wikipedia_audit" / "feature_preparation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Jointure OK : {len(enriched)} morceaux, {report['tracks_matched']} couverts, {len(wiki_numeric)} nouvelles variables.")
    print(f"Test identique à la baseline : {n_test} morceaux. Rapport : {out}")
    if args.check_only:
        print("Contrôles terminés. Aucun entraînement lancé.")
        return

    # XGBoost accepte les NaN numériques. Le one-hot du genre Spotify est
    # ajusté par le pipeline de Baptiste à l'intérieur de chaque pli du train.
    models = {"XGBoost": xgboost(feature_set["numeric"], feature_set["categorical"])}
    summary, predictions = experiments.evaluate_models(enriched, feature_set["numeric"], feature_set["categorical"], models)
    experiments.save_experiment("wikipedia_metadata", feature_set, summary, predictions)
    print(summary.drop(columns="best_params").to_string(index=False))


if __name__ == "__main__":
    main()
