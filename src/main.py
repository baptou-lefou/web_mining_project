"""Point d'entrée : lance une étape du projet, ou tout.

Lancement :
  uv run python src/main.py                          toutes les étapes, sauf les collectes
  uv run python src/main.py clean                    une seule étape (noms ci-dessous)
  uv run python src/main.py wikipedia --limit 100    les options sont transmises au script

Chaque étape se lance aussi seule : uv run python src/p2_clean/clean.py
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent

# Étapes lancées par défaut, dans l'ordre : nom -> script
STEPS = {
    "explore": "p1_load_explore/explore.py",
    "clean": "p2_clean/clean.py",
    "lyrics_clean": "p4_common_dataset/lyrics_clean.py",
    "common_dataset": "p4_common_dataset/common_dataset.py",
    "lyrics_features": "p5_features/lyrics_features.py",
    "lyrics_preprocessing": "p6_text_mining/lyrics_preprocessing.py",
    "lyrics_tfidf": "p6_text_mining/lyrics_tfidf.py",
    "lyrics_doc2vec": "p6_text_mining/lyrics_doc2vec.py",
    "lyrics_bert": "p6_text_mining/lyrics_bert.py",
    "lyrics_bert_finetuned": "p6_text_mining/lyrics_bert_finetuned.py",
    "biographies_bert": "p6_text_mining/biographies_bert.py",
    # partie 7 (link analysis) : à venir
    "baseline": "p8_experiments/baseline.py",
    "baseline_vs_lyrics_features": "p8_experiments/baseline_vs_lyrics_features.py",
    "baseline_vs_lyrics_tfidf": "p8_experiments/baseline_vs_lyrics_tfidf.py",
    "baseline_vs_lyrics_doc2vec": "p8_experiments/baseline_vs_lyrics_doc2vec.py",
    "baseline_vs_lyrics_bert": "p8_experiments/baseline_vs_lyrics_bert.py",
    "baseline_vs_lyrics_bert_finetuned": "p8_experiments/baseline_vs_lyrics_bert_finetuned.py",
    "baseline_vs_lyrics_pca": "p8_experiments/baseline_vs_lyrics_pca.py",
    "baseline_vs_biographies": "p8_experiments/baseline_vs_biographies.py",
    "baseline_vs_doc2vec_biographies": "p8_experiments/baseline_vs_doc2vec_biographies.py",
    "baseline_vs_best_texts": "p8_experiments/baseline_vs_best_texts.py",
    "summary": "p8_experiments/summary.py",
}

# Collectes sur le web : plusieurs heures, donc seulement si on les demande par leur nom
COLLECTS = {
    "lrclib": "p3_scraping/lrclib.py",
    "listenbrainz": "p3_scraping/listenbrainz.py",
    "wikipedia": "p3_scraping/wikipedia.py",
}


def run_step(script, options=()):
    """Lance un script comme dans le terminal, et s'arrête s'il échoue."""
    print(f"\n>>> {script}", flush=True)
    result = subprocess.run([sys.executable, str(SRC / script), *options])
    if result.returncode != 0:
        sys.exit(f"Arrêt : {script} a échoué.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for script in STEPS.values():
            run_step(script)
    else:
        name, options = sys.argv[1], sys.argv[2:]
        scripts = STEPS | COLLECTS
        if name not in scripts:
            sys.exit(f"Étape inconnue : {name}. Étapes possibles : {', '.join(scripts)}")
        run_step(scripts[name], options)
