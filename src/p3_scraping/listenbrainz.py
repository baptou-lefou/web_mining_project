"""Retrouve chaque artiste sur ListenBrainz, puis demande sa fiche et les artistes qui lui ressemblent.

Besoins   : data/2_clean/, la liste des chansons de lyrics_filter.py, LISTENBRAINZ_TOKEN dans api_keys.txt
Sorties   : songs.csv, credits.csv, artists.csv et similar_artists.csv, dans data/3_scraped/listenbrainz/
Lancement : uv run python src/p3_scraping/listenbrainz.py
Reprise   : chaque réponse est enregistrée tout de suite. Si on relance, ce qui est déjà fait est sauté.
"""
import re
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from outils import config  # noqa: E402
from outils.web import add_rows, ask_json  # noqa: E402

API = config.LISTENBRAINZ_API
TOKEN = dotenv_values(config.API_KEYS_PATH)["LISTENBRAINZ_TOKEN"]
ALGORITHM = "session_based_days_7500_session_300_contribution_5_threshold_10_limit_100_filter_True_skip_30"
BATCH = 50          # nombre de chansons ou d'artistes par requête
MAX_GAP_MS = 5000   # écart de durée accepté entre Spotify et ListenBrainz : 5 secondes

SONGS_PATH = config.LISTENBRAINZ_DIR / "songs.csv"
CREDITS_PATH = config.LISTENBRAINZ_DIR / "credits.csv"
ARTISTS_PATH = config.LISTENBRAINZ_DIR / "artists.csv"
SIMILAR_PATH = config.LISTENBRAINZ_DIR / "similar_artists.csv"

# Les trois essais pour retrouver une chanson, du plus précis au plus large : (artiste envoyé, titre envoyé)
ATTEMPTS = [("main_artist", "track_name"), ("main_artist", "short_title"), ("all_artists", "short_title")]


# --- Préparation des noms --------------------------------------------------------------
def shorten(text):
    """« Symphony (feat. Zara Larsson) » devient « Symphony », « Hello - Remastered » devient « Hello »."""
    short = re.sub(r"\(.*?\)|\[.*?\]| - .*", "", text).strip()
    return short or text   # si tout était entre parenthèses, on garde le texte complet


def simplify(text):
    """« Hello (Live) » et « hello » deviennent « hello » : sert à comparer deux noms."""
    return re.sub(r"\W", "", shorten(text).lower())   # sans majuscules, espaces ni ponctuation


def load_songs():
    """Les chansons dont on a les paroles (ou instrumentales) : les seules utiles au projet."""
    songs = pd.read_csv(config.CLEAN_PATH, usecols=["track_id", "track_name", "main_artist", "artists", "duration_ms"])
    selection = pd.read_csv(config.LYRICS_SELECTION_PATH, usecols=["track_id"])
    songs = songs[songs["track_id"].isin(selection["track_id"])].copy()

    songs["short_title"] = songs["track_name"].map(shorten)
    # « Clean Bandit;Zara Larsson » (Spotify) devient « Clean Bandit feat. Zara Larsson » (ListenBrainz)
    songs["all_artists"] = songs["artists"].str.replace(";", " feat. ", n=1).str.replace(";", " & ")
    return songs


# --- Étape 1 : chanson -> identifiant de l'artiste -------------------------------------
def identify(songs, artist_column, title_column):
    """Cherche des chansons. Complète celles dont le titre, l'artiste ET la durée concordent."""
    # Le site refuse plus de 250 caractères par chanson : on coupe les noms très longs
    question = [{"artist_name": song[artist_column][:100], "recording_name": song[title_column][:140]} for song in songs]
    answers = ask_json("POST", f"{API}/metadata/lookup/", TOKEN, json={"recordings": question})
    answers = [answer for answer in answers if answer.get("recording_mbid")]
    if not answers:
        return

    # La fiche de chaque chanson trouvée : durée, artistes, année, musiciens
    ids = ",".join(answer["recording_mbid"] for answer in answers)
    cards = ask_json("GET", f"{API}/metadata/recording/", TOKEN,
                params={"recording_mbids": ids, "inc": "artist release"})

    for answer in answers:
        song, card = songs[answer["index"]], cards.get(answer["recording_mbid"])
        if card is None:
            continue
        recording, artist = card["recording"], card["artist"]["artists"][0]   # [0] : le premier artiste crédité
        gap = (recording.get("length") or 0) - song["duration_ms"]

        same_title = simplify(answer["recording_name"]) == simplify(song["track_name"])
        same_artist = simplify(song["main_artist"]) in [simplify(answer["artist_credit_name"]), simplify(artist["name"])]
        if same_title and same_artist and abs(gap) <= MAX_GAP_MS:
            date = recording.get("first_release_date") or card.get("release", {}).get("year") or ""
            everyone = [person["artist_mbid"] for person in card["artist"]["artists"]]   # tous les artistes d'un duo
            song.update(artist_mbid=artist["artist_mbid"], all_artist_mbids="|".join(everyone),
                        recording_mbid=answer["recording_mbid"],
                        release_year=str(date)[:4], gap_s=round(gap / 1000, 1), credits=recording.get("rels") or [])


def find_artists(songs):
    """Cherche toutes les chansons, par paquets, et enregistre l'identifiant de leur artiste."""
    if SONGS_PATH.exists():
        songs = songs[~songs["track_id"].isin(pd.read_csv(SONGS_PATH)["track_id"])]

    for start in tqdm(range(0, len(songs), BATCH), desc="1. Chansons"):
        batch = songs.iloc[start:start + BATCH].to_dict("records")

        asked = set()   # ce qu'on a déjà demandé, pour ne pas poser deux fois la même question
        for artist_column, title_column in ATTEMPTS:
            to_find = [song for song in batch if "artist_mbid" not in song
                       and (song[artist_column], song[title_column]) not in asked]
            if to_find:
                identify(to_find, artist_column, title_column)
                asked.update((song[artist_column], song[title_column]) for song in to_find)
                time.sleep(0.3)

        # Le nombre d'écoutes des chansons retrouvées
        found = [song["recording_mbid"] for song in batch if "recording_mbid" in song]
        counts = ask_json("POST", f"{API}/popularity/recording", TOKEN, json={"recording_mbids": found}) if found else []
        counts = {count["recording_mbid"]: count for count in counts}

        rows, credits = [], []
        for song in batch:
            count = counts.get(song.get("recording_mbid"), {})
            rows.append({"track_id": song["track_id"], "main_artist": song["main_artist"],
                         "artist_mbid": song.get("artist_mbid"), "all_artist_mbids": song.get("all_artist_mbids"),
                         "recording_mbid": song.get("recording_mbid"),
                         "release_year": song.get("release_year"), "gap_s": song.get("gap_s"),
                         "listens": count.get("total_listen_count"), "listeners": count.get("total_user_count")})
            for person in song.get("credits", []):
                credits.append({"track_id": song["track_id"], "artist_mbid": person.get("artist_mbid"),
                                "artist_name": person.get("artist_name"), "type": person.get("type"),
                                "instrument": person.get("instrument")})
        add_rows(CREDITS_PATH, credits)
        add_rows(SONGS_PATH, rows)


# --- Étape 2 : identifiant -> fiche de l'artiste ---------------------------------------
def get_artists():
    """Demande la fiche de chaque artiste retrouvé : type, pays, dates, tags et popularité."""
    songs = pd.read_csv(SONGS_PATH)
    # Deux artistes peuvent porter le même nom : le moins fréquent devient « Luciano (2) »
    usual = songs.groupby("main_artist")["artist_mbid"].transform(lambda ids: ids.mode().get(0))
    namesake = songs["artist_mbid"].notna() & (songs["artist_mbid"] != usual)
    songs.loc[namesake, "main_artist"] += " (2)"
    songs.to_csv(SONGS_PATH, index=False)

    # Chaque nom n'a plus qu'un identifiant : une ligne par artiste
    artists = songs.dropna(subset=["artist_mbid"])[["main_artist", "artist_mbid"]].drop_duplicates()
    if ARTISTS_PATH.exists():
        artists = artists[~artists["main_artist"].isin(pd.read_csv(ARTISTS_PATH)["main_artist"])]

    for start in tqdm(range(0, len(artists), BATCH), desc="2. Fiches"):
        batch = artists.iloc[start:start + BATCH]
        ids = batch["artist_mbid"].drop_duplicates().tolist()
        cards = ask_json("GET", f"{API}/metadata/artist/", TOKEN, params={"artist_mbids": ",".join(ids), "inc": "tag"})
        cards = {card["artist_mbid"]: card for card in cards}
        counts = ask_json("POST", f"{API}/popularity/artist", TOKEN, json={"artist_mbids": ids})
        counts = {count["artist_mbid"]: count for count in counts}

        rows = []
        for artist in batch.to_dict("records"):
            card, count = cards.get(artist["artist_mbid"], {}), counts.get(artist["artist_mbid"], {})
            tags = card.get("tag", {}).get("artist") or []
            tags = sorted(tags, key=lambda tag: tag["count"], reverse=True)   # le plus voté d'abord
            rows.append({**artist, "type": card.get("type"), "gender": card.get("gender"), "area": card.get("area"),
                         "begin_year": card.get("begin_year"), "end_year": card.get("end_year"),
                         "tags": "|".join(tag["tag"] for tag in tags),
                         # Les liens externes : « youtube=https://...|official homepage=https://... »
                         "links": "|".join(f"{site}={link}" for site, link in card.get("rels", {}).items()),
                         "listens": count.get("total_listen_count"), "listeners": count.get("total_user_count")})
        add_rows(ARTISTS_PATH, rows)
        time.sleep(0.3)


# --- Étape 3 : identifiant -> artistes similaires --------------------------------------
def get_similar_artists():
    """Demande les artistes écoutés par les mêmes personnes, un artiste par requête."""
    ids = pd.read_csv(ARTISTS_PATH)["artist_mbid"].drop_duplicates()
    if SIMILAR_PATH.exists():
        ids = ids[~ids.isin(pd.read_csv(SIMILAR_PATH)["artist_mbid"])]

    for mbid in tqdm(ids, desc="3. Similaires"):
        answers = ask_json("GET", f"{config.LISTENBRAINZ_LABS_API}/similar-artists/json",
                      params={"artist_mbids": mbid, "algorithm": ALGORITHM})
        rows = [{"artist_mbid": mbid, "similar_mbid": other["artist_mbid"], "similar_name": other["name"],
                 "score": other["score"]} for other in answers]
        # Aucun artiste similaire : on note une ligne vide, pour ne pas reposer la question à la reprise
        add_rows(SIMILAR_PATH, rows or [{"artist_mbid": mbid, "similar_mbid": None, "similar_name": None, "score": None}])
        time.sleep(0.3)


if __name__ == "__main__":
    config.LISTENBRAINZ_DIR.mkdir(parents=True, exist_ok=True)
    find_artists(load_songs())
    get_artists()
    get_similar_artists()
