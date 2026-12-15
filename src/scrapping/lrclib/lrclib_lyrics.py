"""Scraping LRCLIB : paroles (simples et synchronisées) des morceaux de la table nettoyée.

Lancement : uv run python src/scrapping/lrclib/lrclib_lyrics.py
Besoins :
  - la table nettoyée data/2_clean_data/clean_dataset_spotify.csv (lancer d'abord p2_clean.py) ;
  - le fichier api_keys.txt à la racine, avec LRCLIB_APP_ID et LRCLIB_CONTACT (adresse de contact).

Pour chaque morceau (artiste = main_artist, tous les morceaux, sans filtre de langue) :
  1. /api/get avec le titre, l'artiste, l'album et la durée arrondie (404 = non trouvé) ;
  2. sinon /api/search avec le titre et l'artiste : on garde le résultat dont la durée est
     la plus proche, si l'écart est d'au plus 2 s.

Politesse envers l'API : une requête à la fois, au moins 0,4 s entre deux requêtes
(150 requêtes / min au maximum). Sur un 429 ou un 503, on attend Retry-After ; sur une
autre erreur 5xx ou un timeout, on réessaie 3 fois avec un délai croissant.

Reprise : le fichier de sortie est sauvegardé tous les 10 morceaux (et à l'arrêt).
À la relance, il est relu et les morceaux déjà traités sont sautés. Un morceau en
erreur n'est pas enregistré (l'erreur s'affiche) : il sera retenté à la relance suivante.

Sortie : data/3_scraped_data/lrclib/lyrics_lrclib.parquet, une ligne par morceau traité.
"""
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from dotenv import dotenv_values
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[2]))  # dossier src/, pour importer outils
from outils import config  # noqa: E402

MIN_INTERVAL_S = 0.4          # au moins 0,4 s entre deux requêtes (150 / min au maximum)
TIMEOUT_S = 20                # délai maximum d'attente d'une réponse
MAX_RETRIES = 3               # nouvelles tentatives sur une erreur 5xx ou un timeout
MAX_RATE_LIMIT_WAITS = 5      # attentes maximum sur des 429 / 503 avant d'abandonner le morceau
DEFAULT_RETRY_AFTER_S = 30    # attente si l'API ne donne pas de Retry-After
MAX_DURATION_DIFF_S = 2       # écart de durée maximum accepté pour un résultat de /search
SAVE_EVERY = 10               # sauvegarde du fichier tous les 10 morceaux : un arrêt en fait perdre 9 au plus

# Colonnes du fichier de sortie : celles demandées, puis des informations en plus
COLUMNS = ["track_id", "track_name", "artists", "duration_s",
           "lrclib_id", "lrc_track_name", "lrc_artist_name", "lrc_album_name", "lrc_duration",
           "instrumental", "plainLyrics", "syncedLyrics", "match_method", "lyrics_found", "has_synced"]
EXTRA_COLUMNS = ["main_artist", "album_name",   # artiste et album envoyés à l'API
                 "duration_diff",               # écart (s) entre la durée Spotify et celle de LRCLIB
                 "n_lines",                     # nombre de lignes non vides des paroles
                 "scraped_at"]                  # date de la collecte

last_request = 0.0  # heure de la dernière requête, pour respecter le rythme


# --- Données ------------------------------------------------------------------------
def load_tracks():
    """Morceaux de la table nettoyée, avec la durée en secondes."""
    if not config.CLEAN_PATH.exists():
        raise FileNotFoundError(
            f"Table nettoyée introuvable : {config.CLEAN_PATH.relative_to(config.ROOT)}. "
            "Lance d'abord la partie 2 : uv run python src/p2_clean.py"
        )
    columns = ["track_id", "track_name", "artists", "main_artist", "album_name", "duration_ms"]
    tracks = pd.read_csv(config.CLEAN_PATH, usecols=columns)
    tracks["duration_s"] = tracks["duration_ms"] / 1000
    return tracks


def make_session():
    """Session HTTP avec les en-têtes demandés par LRCLIB (lus dans api_keys.txt)."""
    keys = dotenv_values(config.API_KEYS_PATH)
    app_id = keys.get("LRCLIB_APP_ID")
    contact = keys.get("LRCLIB_CONTACT")
    if not app_id:
        raise SystemExit(f"LRCLIB_APP_ID manquant dans {config.API_KEYS_PATH.name} (à la racine du projet).")

    # Sans contact, on s'identifie quand même, avec le seul nom du projet
    user_agent = "danceability-webmining/0.1"
    if contact:
        user_agent += f" ({contact})"

    session = requests.Session()
    session.headers.update({"Lrclib-App-Id": app_id, "User-Agent": user_agent})
    return session


# --- Requêtes -----------------------------------------------------------------------
def retry_after(response):
    """Attente demandée par l'API (en-tête Retry-After, en secondes)."""
    value = response.headers.get("Retry-After", "")
    return float(value) if value.isdigit() else DEFAULT_RETRY_AFTER_S


def call_api(session, endpoint, params):
    """Une requête à l'API LRCLIB. Renvoie le JSON, ou None si la réponse est 404.
    Lève une erreur si toutes les tentatives échouent."""
    global last_request
    retries = 0
    rate_limit_waits = 0

    while True:
        # Rythme : au moins MIN_INTERVAL_S depuis la requête précédente
        wait = MIN_INTERVAL_S - (time.monotonic() - last_request)
        if wait > 0:
            time.sleep(wait)
        last_request = time.monotonic()

        try:
            response = session.get(f"{config.LRCLIB_API}/{endpoint}", params=params, timeout=TIMEOUT_S)
        except (requests.Timeout, requests.ConnectionError) as error:
            problem = f"{type(error).__name__}"
        else:
            if response.status_code == 404:  # non trouvé
                return None

            # Trop de requêtes / service indisponible : on attend ce que l'API demande, plus un petit aléa
            if response.status_code in (429, 503):
                rate_limit_waits += 1
                if rate_limit_waits > MAX_RATE_LIMIT_WAITS:
                    response.raise_for_status()
                time.sleep(retry_after(response) + random.uniform(0, 3))
                continue

            if response.status_code < 500:
                response.raise_for_status()  # autre erreur 4xx : on abandonne ce morceau
                return response.json()
            problem = f"erreur {response.status_code}"

        # Autre erreur 5xx ou timeout : on réessaie avec un délai croissant (2, 4, 8 s)
        retries += 1
        if retries > MAX_RETRIES:
            raise RuntimeError(f"{problem} après {MAX_RETRIES} nouvelles tentatives")
        time.sleep(2 ** retries)


def find_lyrics(session, track):
    """Cherche les paroles d'un morceau. Renvoie (résultat LRCLIB ou None, méthode)."""
    # 1. Recherche exacte : titre, artiste, album et durée
    params = {"track_name": track.track_name, "artist_name": track.main_artist,
              "album_name": track.album_name, "duration": round(track.duration_s)}
    result = call_api(session, "get", params)
    if result is not None:
        return result, "get"

    # 2. Recherche plus large (titre + artiste) : on garde la durée la plus proche, à 2 s près
    results = call_api(session, "search", {"track_name": track.track_name, "artist_name": track.main_artist}) or []
    candidates = [r for r in results
                  if r.get("duration") is not None and abs(r["duration"] - track.duration_s) <= MAX_DURATION_DIFF_S]
    if candidates:
        best = min(candidates, key=lambda r: abs(r["duration"] - track.duration_s))
        return best, "search"

    return None, "not_found"


def make_row(track, result, method):
    """Une ligne du fichier de sortie, à partir de la réponse de LRCLIB."""
    found = result or {}
    plain = found.get("plainLyrics") or None    # chaîne vide -> None
    synced = found.get("syncedLyrics") or None
    lrc_duration = found.get("duration")

    return {
        "track_id": track.track_id,
        "track_name": track.track_name,
        "artists": track.artists,
        "duration_s": track.duration_s,
        "lrclib_id": found.get("id"),
        "lrc_track_name": found.get("trackName"),
        "lrc_artist_name": found.get("artistName"),
        "lrc_album_name": found.get("albumName"),
        "lrc_duration": lrc_duration,
        "instrumental": found.get("instrumental"),
        "plainLyrics": plain,
        "syncedLyrics": synced,
        "match_method": method,
        "lyrics_found": plain is not None or synced is not None,
        "has_synced": synced is not None,
        # Informations en plus
        "main_artist": track.main_artist,
        "album_name": track.album_name,
        "duration_diff": abs(lrc_duration - track.duration_s) if lrc_duration is not None else None,
        "n_lines": sum(1 for line in plain.splitlines() if line.strip()) if plain else 0,
        "scraped_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# --- Sauvegarde ---------------------------------------------------------------------
def load_done():
    """Morceaux déjà traités (fichier de sortie d'une collecte précédente), en liste de lignes."""
    if not config.LRCLIB_LYRICS_PATH.exists():
        return []
    return pd.read_parquet(config.LRCLIB_LYRICS_PATH).to_dict("records")


def save(rows):
    """Réécrit le fichier parquet avec toutes les lignes collectées."""
    lyrics = pd.DataFrame(rows, columns=COLUMNS + EXTRA_COLUMNS)
    # Types : entier avec valeurs manquantes possibles, booléen
    lyrics["lrclib_id"] = lyrics["lrclib_id"].astype("Int64")
    lyrics["instrumental"] = lyrics["instrumental"].astype("boolean")
    lyrics.to_parquet(config.LRCLIB_LYRICS_PATH, index=False)
    return lyrics


def print_summary(lyrics):
    """Bilan de la collecte."""
    n = len(lyrics)
    print(f"\nBilan sur {n} morceaux :")
    for method, count in lyrics["match_method"].value_counts().items():
        print(f"  {method:<10} {count:>7}  ({count / n:.1%})")
    print(f"  paroles trouvées      : {lyrics['lyrics_found'].mean():.1%}")
    print(f"  paroles synchronisées : {lyrics['has_synced'].mean():.1%}")
    print(f"  instrumentaux         : {lyrics['instrumental'].fillna(False).mean():.1%}")


# --- Collecte -----------------------------------------------------------------------
def scrape_lrclib():
    tracks = load_tracks()
    config.LRCLIB_DIR.mkdir(parents=True, exist_ok=True)

    # Reprise : on saute les morceaux déjà dans le fichier de sortie
    rows = load_done()
    done = {row["track_id"] for row in rows}
    todo = tracks[~tracks["track_id"].isin(done)]
    print(f"{len(tracks)} morceaux, {len(tracks) - len(todo)} déjà traités, {len(todo)} à traiter")

    session = make_session()
    n_errors = 0
    n_new = 0
    try:
        progress = tqdm(todo.itertuples(index=False), total=len(todo), desc="LRCLIB", unit="morceau")
        for track in progress:
            try:
                result, method = find_lyrics(session, track)
            except (requests.RequestException, RuntimeError) as error:
                # Le morceau n'est pas enregistré : il sera retenté à la relance
                n_errors += 1
                tqdm.write(f"erreur pour {track.track_id} ({track.main_artist} - {track.track_name}) : {error}")
                continue

            rows.append(make_row(track, result, method))
            n_new += 1
            if n_new % SAVE_EVERY == 0:
                save(rows)
            progress.set_postfix(erreurs=n_errors)
    finally:
        # Dernière sauvegarde, même après Ctrl+C
        if rows:
            lyrics = save(rows)
            print(f"{len(lyrics)} morceaux -> {config.LRCLIB_LYRICS_PATH.relative_to(config.ROOT)}")

    if rows:
        print_summary(lyrics)
    if n_errors:
        print(f"{n_errors} morceaux en erreur : relance le script pour les retenter.")


if __name__ == "__main__":
    scrape_lrclib()
