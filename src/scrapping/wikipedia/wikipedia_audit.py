"""Audit reproductible des données Wikipédia (sans aucune requête réseau).

Depuis la racine du dépôt :
  uv run python src/scrapping/wikipedia/wikipedia_audit.py
"""
import json
import sqlite3
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data/3_scraped_data/wikipedia'
OUT = ROOT / 'results/4_wikipedia_audit'


def audit(data=DATA, out=OUT, check_parquet=True):
    artists = pd.read_csv(data / 'artists_wikipedia.csv', keep_default_na=False)
    links = pd.read_csv(data / 'artist_links.csv', keep_default_na=False)
    matched = artists[artists.status == 'matched']
    total_tracks = int(artists.n_tracks.sum())
    covered_tracks = int(matched.n_tracks.sum())
    non_latin = artists.main_artist.map(lambda name: any(
        ch.isalpha() and 'LATIN' not in unicodedata.name(ch, '') for ch in name
    ))

    # Contrôles de cohérence : SQLite est la sauvegarde de référence.
    with sqlite3.connect((data / 'checkpoint.sqlite3').resolve().as_uri() + '?mode=ro', uri=True) as db:
        integrity = db.execute('PRAGMA quick_check').fetchall() == [('ok',)]
        rows = db.execute('SELECT name, record, edges FROM artists').fetchall()
    saved_artists = pd.DataFrame([json.loads(r[1]) for r in rows])
    saved_links = pd.DataFrame([edge for r in rows for edge in json.loads(r[2])], columns=links.columns)
    assert integrity, 'Base SQLite non intègre'
    assert artists.main_artist.is_unique, 'Doublons artistes'
    assert not links.duplicated().any(), 'Doublons relations'
    assert set(artists.status) <= {'matched', 'unmatched'}, 'Statut inattendu'
    cols = ['status', 'n_tracks']
    pd.testing.assert_frame_equal(
        artists.set_index('main_artist')[cols].sort_index(),
        saved_artists.set_index('main_artist')[cols].sort_index(), check_dtype=False)
    assert len(links) == len(saved_links) and set(links.itertuples(index=False, name=None)) == set(saved_links.itertuples(index=False, name=None)), 'Relations CSV et SQLite différentes'
    assert links.source.isin(matched.main_artist).all(), 'Source de relation inconnue'
    assert matched.wikipedia_url.ne('').all() and matched.wikipedia_url.is_unique, 'URL source manquante ou dupliquée'
    parquet_ok = None
    if check_parquet:
        parquet = pd.read_parquet(data / 'artists_wikipedia.parquet')
        pd.testing.assert_frame_equal(
            artists.set_index('main_artist')[cols].sort_index(),
            parquet.set_index('main_artist')[cols].sort_index(), check_dtype=False)
        parquet_ok = True

    # Les URL cibles connues donnent des correspondances internes candidates,
    # pas une vérification sémantique de la relation.
    fields = ['biography', 'genres', 'years_active', 'start_year', 'labels',
              'birth_info', 'origin', 'occupations', 'members', 'past_members', 'instruments']
    completeness = pd.DataFrame({'variable': fields,
        'available': [int(matched[f].ne('').sum()) for f in fields]})
    completeness['matched_artists'] = len(matched)
    completeness['coverage_pct'] = (100 * completeness.available / len(matched)).round(2)
    relations = links.relation.value_counts().rename_axis('relation').reset_index(name='count')
    summary = {
        'artists_total': len(artists), 'artists_matched': len(matched),
        'artists_unmatched': len(artists) - len(matched),
        'artist_coverage_pct': round(100 * len(matched) / len(artists), 2),
        'tracks_total': total_tracks, 'tracks_covered': covered_tracks,
        'track_coverage_pct': round(100 * covered_tracks / total_tracks, 2),
        'candidate_links': len(links), 'link_source_artists': int(links.source.nunique()),
        'candidate_links_to_known_urls': int(links.target_url.isin(matched.wikipedia_url).sum()),
        'verified_links': int(links.target_verified.astype(str).str.lower().eq('true').sum()),
        'names_with_non_latin_letters': int(non_latin.sum()),
        'matched_names_with_non_latin_letters': int((non_latin & artists.status.eq('matched')).sum()),
        'sqlite_integrity_ok': integrity, 'parquet_keys_status_counts_ok': parquet_ok,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    completeness.to_csv(out / 'field_coverage.csv', index=False)
    relations.to_csv(out / 'relation_counts.csv', index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == '__main__':
    audit()
