"""Partie 4 : jeu de données commun à toutes les sources, et découpage train / test.

Lancement : uv run python src/p4_common_dataset/common_dataset.py
Besoins :
  - la table nettoyée data/2_clean/clean_dataset_spotify.csv (p2_clean/clean.py) ;
  - les paroles nettoyées data/4_common_dataset/lyrics_clean.parquet (p4_common_dataset/lyrics_clean.py) ;
  - les artistes Wikipédia et ListenBrainz, dans data/3_scraped/ (p3_scraping/).

On ne garde que les morceaux présents dans TOUTES les sources :
  - paroles : le morceau a des paroles anglaises, ou il est instrumental ;
  - Wikipédia : la page de l'artiste principal a été trouvée ;
  - ListenBrainz : l'artiste principal a été identifié.
Ainsi, toutes les expériences sont comparées sur exactement les mêmes morceaux.

« Présent partout » ne veut pas dire « aucune case vide » : un groupe n'a pas de genre
(homme / femme), un chanteur n'a pas forcément d'instrument renseigné. Ces cases restent
vides (NaN), elles ne sont ni inventées ni utilisées pour retirer des morceaux.

Le découpage train / test est fait ici, une seule fois, et enregistré dans la colonne
« split » : les métriques des paroles, le text mining et les expériences lisent cette table.

Sorties :
  - data/4_common_dataset/common_dataset.csv : une ligne par morceau, toutes les sources jointes ;
  - results/4_common_dataset/ : journal (morceaux retirés par chaque source) et
    contrôle des colonnes (source, type, cases vides), en CSV et en image.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section, print_table  # noqa: E402
from p2_clean.clean import log_step  # noqa: E402  même journal que le nettoyage de la partie 2

PART_TITLE = "PARTIE 4 : JEU DE DONNÉES COMMUN"

# Colonnes reprises de chaque source : {nom d'origine: nom dans la table commune}.
# Les textes longs (paroles, biographies) restent dans leur fichier : ils se rejoignent
# par track_id (paroles) ou main_artist (biographies).
WIKIPEDIA_COLUMNS = {
    "genres": "wiki_genres", "origin": "wiki_origin", "start_year": "wiki_start_year",
    "instruments": "wiki_instruments", "labels": "wiki_labels", "occupations": "wiki_occupations",
}
LB_ARTIST_COLUMNS = {
    "type": "lb_type", "gender": "lb_gender", "area": "lb_area", "begin_year": "lb_begin_year",
    "total_listen_count": "lb_artist_listens", "total_user_count": "lb_artist_listeners",
}
# Informations sur le morceau lui-même : vides si ListenBrainz n'a pas retrouvé ce morceau précis
LB_TRACK_COLUMNS = {"first_release_date": "lb_release_date", "total_listen_count": "lb_track_listens"}


# --- Lecture des sources -----------------------------------------------------------
def load_sources():
    """Lit les tables de chaque source. Renvoie (tracks, lyrics, wikipedia, lb_artists, lb_tracks)."""
    listenbrainz = config.LISTENBRAINZ_DIR / "parquet"
    for path in [config.CLEAN_PATH, config.LYRICS_CLEAN_PATH, config.WIKIPEDIA_ARTISTS_PATH,
                 listenbrainz / "artists.parquet"]:
        if not path.exists():
            raise FileNotFoundError(f"Fichier introuvable : {path.relative_to(config.ROOT)}. "
                                    "Voir les besoins au début de ce script.")

    tracks = pd.read_csv(config.CLEAN_PATH)
    lyrics = pd.read_parquet(config.LYRICS_CLEAN_PATH, columns=["track_id", "is_instrumental"])

    # Wikipédia : seulement les artistes dont la page a été trouvée
    wikipedia = pd.read_csv(config.WIKIPEDIA_ARTISTS_PATH)
    wikipedia = wikipedia[wikipedia["status"] == "matched"]
    wikipedia = wikipedia[["main_artist", *WIKIPEDIA_COLUMNS]].rename(columns=WIKIPEDIA_COLUMNS)

    # ListenBrainz : nom Spotify -> identifiant MusicBrainz (MBID) -> informations sur l'artiste
    names = pd.read_parquet(listenbrainz / "artist_name_matches.parquet").dropna(subset=["artist_mbid"])
    names = names[["spotify_artist_name", "artist_mbid"]].rename(columns={"spotify_artist_name": "main_artist"})
    artists = pd.read_parquet(listenbrainz / "artists.parquet")
    artists = artists[["artist_mbid", *LB_ARTIST_COLUMNS]].rename(columns=LB_ARTIST_COLUMNS)
    lb_artists = names.merge(artists, on="artist_mbid", validate="many_to_one")

    lb_tracks = pd.read_parquet(listenbrainz / "recordings.parquet", columns=["track_id", *LB_TRACK_COLUMNS])
    lb_tracks = lb_tracks.rename(columns=LB_TRACK_COLUMNS)
    return tracks, lyrics, wikipedia, lb_artists, lb_tracks


# --- Morceaux communs --------------------------------------------------------------
def keep_common_tracks(tracks, lyrics, wikipedia, lb_artists, lb_tracks, log):
    """Garde les morceaux présents partout, puis joint les colonnes de chaque source."""
    df = log_step(log, "0. Table nettoyée", tracks, tracks, "point de départ (partie 2)")
    df = log_step(log, "1. Paroles", df, df[df["track_id"].isin(lyrics["track_id"])],
                  "paroles anglaises, ou morceau instrumental")
    df = log_step(log, "2. Wikipédia", df, df[df["main_artist"].isin(wikipedia["main_artist"])],
                  "page de l'artiste principal trouvée")
    df = log_step(log, "3. ListenBrainz", df, df[df["main_artist"].isin(lb_artists["main_artist"])],
                  "artiste principal identifié")

    # validate : erreur si une clé est en double dans une source (la jointure ajouterait des lignes)
    n_tracks = len(df)
    df = df.merge(lyrics, on="track_id", validate="one_to_one")
    df = df.merge(wikipedia, on="main_artist", validate="many_to_one")
    df = df.merge(lb_artists, on="main_artist", validate="many_to_one")
    df = df.merge(lb_tracks, on="track_id", how="left", validate="one_to_one")
    assert len(df) == n_tracks, "Une jointure a changé le nombre de morceaux"
    return df


# --- Découpage train / test ----------------------------------------------------------
def add_split(df):
    """Ajoute la colonne « split » (train / test), la même pour toutes les expériences :
    graine fixe, groupée par artiste et stratifiée sur 50 groupes de danceability."""
    # Groupée : tous les morceaux d'un artiste vont du même côté. Le test ne contient
    # donc que des artistes jamais vus à l'entraînement : le modèle ne peut pas
    # "reconnaître" un artiste et redonner sa danceability habituelle.
    artists = df[config.GROUP_COLUMN]
    # Stratifiée : le test garde la même répartition de danceability que le train
    bins = pd.qcut(df[config.TARGET], q=config.N_BINS, labels=False, duplicates="drop")

    # On découpe en 5 parts (1 / TEST_SIZE) d'artistes différents et on garde la 1re comme test
    splitter = StratifiedGroupKFold(n_splits=round(1 / config.TEST_SIZE), shuffle=True, random_state=config.RANDOM_STATE)
    _, test_idx = next(splitter.split(df, bins, groups=artists))
    df["split"] = "train"
    df.loc[df.index[test_idx], "split"] = "test"
    return df


# --- Contrôles ---------------------------------------------------------------------
def source_of(column):
    """Source d'une colonne de la table commune, d'après son nom."""
    if column.startswith("wiki_"):
        return "Wikipédia"
    if column.startswith("lb_") or column == "artist_mbid":
        return "ListenBrainz"
    if column == "split":
        return "découpage"
    if column in config.KEEP_COLUMNS or column == "main_artist":
        return "Spotify"
    return "paroles"


def check_dataset(df):
    """Vérifie la table (arrêt si un contrôle échoue) et décrit chaque colonne."""
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    assert df["track_id"].is_unique, "Morceaux en double"
    assert df[config.TARGET].between(0, 1).all(), "Danceability vide ou hors de [0, 1]"
    assert not set(train["main_artist"]) & set(test["main_artist"]), "Un artiste est dans le train et dans le test"

    print(f"\nMorceaux : {len(df)}, artistes : {df['main_artist'].nunique()}, instrumentaux : {df['is_instrumental'].sum()}")
    print(f"Train : {len(train)} morceaux ({len(train) / len(df):.1%}), {train['main_artist'].nunique()} artistes")
    print(f"Test  : {len(test)} morceaux ({len(test) / len(df):.1%}), {test['main_artist'].nunique()} artistes, aucun en commun")
    print(f"Danceability moyenne : train {train[config.TARGET].mean():.3f}, test {test[config.TARGET].mean():.3f}")

    return pd.DataFrame({
        "colonne": df.columns,
        "source": [source_of(col) for col in df.columns],
        "type": ["nombre" if pd.api.types.is_numeric_dtype(df[col]) else "texte" for col in df.columns],
        "valeurs différentes": [df[col].nunique() for col in df.columns],
        "cases vides (%)": [f"{df[col].isna().mean() * 100:.1f}" for col in df.columns],
    })


# Appel par un fichier extérieur
def build_common_dataset():
    """Construit la table commune, la vérifie et l'enregistre."""
    log = []
    print_section("Morceaux présents dans toutes les sources")
    df = keep_common_tracks(*load_sources(), log)
    df = add_split(df)

    report = pd.DataFrame(log, columns=["étape", "lignes retirées", "lignes restantes", "motif"])
    print_table(report.set_index("étape"), "Journal : morceaux retirés par chaque source")

    print_section("Contrôle des colonnes")
    columns = check_dataset(df)
    print_table(columns.set_index("colonne"), "Colonnes de la table commune")

    config.COMMON_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(config.COMMON_DIR / "common_log.csv", index=False)
    columns.to_csv(config.COMMON_DIR / "columns_check.csv", index=False)
    viz.render_table(report, config.COMMON_DIR, "common_log.png")
    viz.render_table(columns, config.COMMON_DIR, "columns_check.png")

    df.to_csv(config.COMMON_PATH, index=False)
    print(f"\nTable livrée : {len(df)} lignes, {df.shape[1]} colonnes -> {config.COMMON_PATH.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    build_common_dataset()
