"""Trouve la page Wikipédia de chaque artiste grâce à son identifiant, puis lit la page avec BeautifulSoup.

Besoin    : data/3_scraped/listenbrainz/artists.csv (par src/p3_scraping/listenbrainz.py)
Sorties   : page_titles.csv, html/ (les pages complètes) et artists_wikipedia.csv, dans data/3_scraped/wikipedia/
Lancement : uv run python src/p3_scraping/wikipedia.py
Reprise   : chaque page est enregistrée tout de suite. Si on relance, elle est relue sur le PC, sans Internet.
            Pour ajouter une information oubliée, il suffit donc de compléter read_page() et de relancer.
"""
import gzip
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from outils import config  # noqa: E402
from outils.web import add_rows, ask, ask_json  # noqa: E402

ARTISTS_PATH = config.LISTENBRAINZ_DIR / "artists.csv"
TITLES_PATH = config.WIKIPEDIA_DIR / "page_titles.csv"
HTML_DIR = config.WIKIPEDIA_DIR / "html"
BATCH = 100   # nombre d'artistes par question à Wikidata

# La question posée à Wikidata, dans son langage (SPARQL)
QUESTION = """
SELECT ?mbid ?item ?title WHERE {
  VALUES ?mbid { %s }                                       # nos artistes
  ?item wdt:P434 ?mbid .                                    # P434 = « identifiant MusicBrainz de l'artiste »
  ?page schema:about ?item ;                                # la page qui parle de cet artiste...
        schema:isPartOf <https://en.wikipedia.org/> ;       # ...sur Wikipédia en anglais
        schema:name ?title .                                # son titre
}"""

# Nos colonnes, et le nom de la rubrique dans l'encadré (au pluriel ou au singulier)
FIELDS = {"genres": ["genres", "genre"], "origin": ["origin"], "years_active": ["years active"],
          "labels": ["labels", "label"], "instruments": ["instruments", "instrument"],
          "occupations": ["occupations", "occupation"], "members": ["members"], "past_members": ["past members"]}


# --- Étape 1 : identifiant -> titre de la page -----------------------------------------
def get_titles():
    """Demande à Wikidata le titre de la page Wikipédia en anglais de chaque artiste."""
    artists = pd.read_csv(ARTISTS_PATH).drop_duplicates("artist_mbid")
    names, ids = artists.set_index("artist_mbid")["main_artist"], artists["artist_mbid"]
    if TITLES_PATH.exists():
        ids = ids[~ids.isin(pd.read_csv(TITLES_PATH)["artist_mbid"])]

    for start in tqdm(range(0, len(ids), BATCH), desc="1. Titres"):
        batch = ids.iloc[start:start + BATCH]
        question = QUESTION % " ".join(f'"{mbid}"' for mbid in batch)
        answers = ask_json("POST", "https://query.wikidata.org/sparql", data={"query": question, "format": "json"})

        pages = {}
        for answer in answers["results"]["bindings"]:
            mbid, title = answer["mbid"]["value"], answer["title"]["value"]
            # Rare : deux pages pour un identifiant (erreur de Wikidata). On préfère celle qui porte le nom de l'artiste
            if mbid not in pages or names[mbid].lower() in title.lower():
                pages[mbid] = answer

        rows = []
        for mbid in batch:
            page = pages.get(mbid)   # None : cet artiste n'a pas de page en anglais
            rows.append({"artist_mbid": mbid, "wikidata_id": page["item"]["value"].split("/")[-1] if page else None,
                         "page_title": page["title"]["value"] if page else None})
        add_rows(TITLES_PATH, rows)
        time.sleep(5)


# --- Étape 2 : titre -> page complète --------------------------------------------------
def get_html(mbid, address):
    """Renvoie le HTML d'une page : relu sur le PC si on l'a déjà, sinon téléchargé et enregistré."""
    path = HTML_DIR / f"{mbid}.html.gz"   # .gz : compressé, environ 6 fois plus petit
    if path.exists():
        return gzip.decompress(path.read_bytes()).decode("utf-8")
    html = ask("GET", address).text
    path.write_bytes(gzip.compress(html.encode("utf-8")))
    time.sleep(2)   # une page toutes les 2 secondes, pour respecter le site
    return html


# --- Étape 3 : page -> informations ----------------------------------------------------
def read_page(html):
    """Lit l'encadré, l'introduction, les catégories et les langues d'une page. Renvoie un dictionnaire."""
    soup = BeautifulSoup(html, "html.parser")
    for note in soup.select("sup, style"):   # les notes [1], [2]… et la mise en forme
        note.decompose()

    # L'encadré est un tableau : à gauche le nom de la rubrique (th), à droite sa valeur (td)
    infobox = {}
    for line in soup.select("table.infobox tr"):
        label, value = line.find("th"), line.find("td")
        if label and value:
            items = [item.get_text(" ", strip=True) for item in value.find_all("li")]   # une liste : « house|techno »
            infobox.setdefault(label.get_text(" ", strip=True).lower(), "|".join(items) or value.get_text(" ", strip=True))
    page = {column: next((infobox[name] for name in names if name in infobox), None) for column, names in FIELDS.items()}

    # « 1999–present » : la première année est le début de la carrière
    year = re.search(r"\d{4}", page["years_active"] or "")
    page["start_year"] = year.group() if year else None

    # L'introduction : les paragraphes (p) placés avant le premier titre de partie (h2)
    paragraphs = []
    for tag in soup.select("#mw-content-text p, #mw-content-text h2"):
        if tag.name == "h2":
            break
        if not tag.find_parent("table"):
            paragraphs.append(tag.get_text(" ", strip=True))
    page["biography"] = " ".join(paragraphs).strip()

    # Tout en bas : les catégories. Dans le menu : les autres langues de la page
    page["categories"] = "|".join(link.get_text() for link in soup.select("#mw-normal-catlinks li"))
    page["languages"] = "|".join(link["lang"] for link in soup.select("li.interlanguage-link a[lang]"))
    return page


def get_pages():
    """Télécharge et lit la page de chaque artiste, puis enregistre le tableau."""
    artists = pd.read_csv(ARTISTS_PATH)[["main_artist", "artist_mbid"]]
    artists = artists.merge(pd.read_csv(TITLES_PATH).dropna(), on="artist_mbid")

    rows = []
    for artist in tqdm(artists.to_dict("records"), desc="2. Pages"):
        address = "https://en.wikipedia.org/wiki/" + quote(artist["page_title"].replace(" ", "_"), safe="")
        rows.append({**artist, "wikipedia_url": address, **read_page(get_html(artist["artist_mbid"], address))})
    pd.DataFrame(rows).to_csv(config.WIKIPEDIA_ARTISTS_PATH, index=False)


if __name__ == "__main__":
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    get_titles()
    get_pages()
