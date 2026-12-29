"""Partie 6, script 5 sur 5 : BERT fine-tuné pour prédire la danceability (texte brut -> un score).

Rôle : bert_vectors.py utilise BERT tel quel. Ici, on continue son entraînement sur nos chansons
(fine-tuning) : BERT lit des paroles, devine la danceability, on mesure son erreur et on le corrige.
Chaque chanson est ensuite résumée par un seul nombre, son score : la danceability que BERT devine en
lisant ses paroles.

Lancement : uv run python src/p6_text_mining/lyrics_bert_finetuned.py   (environ 2 heures)
Besoins :
  - les paroles nettoyées data/5_features/lyrics_clean.parquet ;
  - la table commune data/4_common_dataset/common_dataset.csv, pour la danceability, les artistes
    et le découpage train / test ;
  - une carte graphique NVIDIA : sans elle, l'entraînement serait beaucoup trop long.

Étapes :
  1. load_songs() : lit les paroles et la danceability, puis coupe les paroles en tokens ;
  2. train_bert() : fine-tune un BERT ;
  3. predict() : fait deviner à ce BERT la danceability de chansons qu'il n'a jamais vues ;
  4. finetune_all() : recommence pour les 6 BERT, et enregistre les résultats après chacun.

Pourquoi 6 BERT, et pas un seul ? Un BERT se souvient des chansons sur lesquelles il s'est entraîné :
ses prédictions y sont trop bonnes. XGBoost lui ferait donc trop confiance, et la validation croisée
serait faussée. Il faut que chaque chanson soit prédite par un BERT qui ne l'a jamais vue :
  - BERT 1 à 5 : chacun s'entraîne sur 4 plis du train, et prédit le 5e ;
  - BERT 6 : s'entraîne sur tout le train, et prédit le test. C'est le modèle final, le seul gardé.
Chaque chanson est prédite une seule fois : on met les prédictions bout à bout dans une colonne.
Cette méthode s'appelle le cross-fitting. Le schéma est dans results/6_text_mining/lyrics/cross_fitting.png.

Pourquoi un seul nombre, et pas un vecteur comme dans bert_vectors.py ? Chaque BERT remplirait son
vecteur à sa façon : la 12e case n'aurait pas le même sens d'un BERT à l'autre. La danceability
prédite, elle, a le même sens pour les six.

Sorties :
  - data/6_text_mining/lyrics_bert_finetuned.parquet : track_id, bert (numéro du BERT qui a prédit
    la chanson) et bert_finetuned (sa prédiction, vide pour un instrumental).
    Les BERT déjà présents dans ce fichier ne sont pas refaits (le supprimer pour tout refaire).
  - data/6_text_mining/bert_finetuned_model/ : le BERT 6 (ignoré par Git : trop gros)
  - results/6_text_mining/lyrics/
      bert_finetuned_scores.csv  erreur des BERT 1 à 5 sur les chansons qu'ils ont prédites (+ image)
      bert_finetuned_curves.csv  erreur à chaque passage sur les chansons d'entraînement (+ figure)
      cross_fitting.png          schéma : ce que chaque BERT apprend, et ce qu'il prédit
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, logging

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section, print_table  # noqa: E402
from outils.evaluation import make_pairs  # noqa: E402  (les mêmes plis que les expériences)
from p6_text_mining.bert_vectors import PREFIX, load_lyrics  # noqa: E402

PART_TITLE = "PARTIE 6 : FINE-TUNING DE BERT"
SCORES_PATH = config.TEXT_MINING_DIR / "bert_finetuned_scores.csv"
CURVES_PATH = config.TEXT_MINING_DIR / "bert_finetuned_curves.csv"
logging.set_verbosity_error()   # cache un avertissement normal : la sortie ajoutée à BERT n'est pas encore entraînée

# Pourquoi ces réglages ?
#   - 16 chansons par lot, vitesse de 0,00002 et 3 passages : dans les valeurs conseillées par les
#     auteurs de BERT (Devlin et al., 2019). Une vitesse plus grande risque de lui faire oublier ce
#     qu'il sait déjà de la langue ;
#   - 11 couches figées sur 22 : tout entraîner dépasse la mémoire de la carte (6 Go). Avec moins
#     de couches à corriger, BERT risque aussi moins d'apprendre nos chansons par cœur ;
#   - 8 192 tokens : la limite du modèle. Toutes les chansons sont lues en entier, sauf un mix DJ.
MAX_TOKENS = 8192      # longueur maximale d'une chanson, et aussi d'un lot complet
BATCH_SIZE = 16        # chansons lues avant chaque correction (moins quand elles sont longues)
LEARNING_RATE = 2e-5   # taille des corrections
EPOCHS = 3             # passages sur les chansons d'entraînement, au maximum
FROZEN_LAYERS = 11     # premières couches de BERT, qu'on ne corrige pas
VALID_SIZE = 0.1       # part des artistes d'entraînement mise de côté pour choisir le meilleur passage


# --- Données ---------------------------------------------------------------------
def load_songs(tokenizer):
    """Tous les morceaux de la table commune, avec leurs paroles coupées en tokens."""
    songs = pd.read_csv(config.COMMON_PATH, usecols=["track_id", "split", config.GROUP_COLUMN, config.TARGET])
    songs = songs.merge(load_lyrics(), on="track_id", how="left", validate="one_to_one")
    texts = (PREFIX + songs["lyrics_clean"]).tolist()   # le même texte que dans bert_vectors.py
    songs["tokens"] = tokenizer(texts, truncation=True, max_length=MAX_TOKENS)["input_ids"]
    return songs


def make_batches(songs):
    """Regroupe les chansons par lots de 16, de longueur proche. Quand elles sont longues, le lot en
    contient moins, pour tenir dans la mémoire de la carte graphique."""
    batches, batch = [], []
    for row, length in songs["tokens"].str.len().sort_values().items():
        # Dans un lot, toutes les chansons prennent la place de la plus longue
        if len(batch) == BATCH_SIZE or (len(batch) + 1) * length > MAX_TOKENS:
            batches.append(batch)
            batch = []
        batch.append(row)
    return batches + [batch]


# --- Lecture par BERT ------------------------------------------------------------
def read_batch(model, tokenizer, songs):
    """Fait lire un lot de chansons à BERT, qui renvoie un nombre par chanson."""
    # pad : complète les textes courts, pour que tout le lot ait la même longueur
    inputs = tokenizer.pad({"input_ids": songs["tokens"].tolist()}, return_tensors="pt").to("cuda")
    with torch.autocast("cuda", dtype=torch.float16):   # nombres sur 16 bits : plus rapide, moins de mémoire
        return model(**inputs).logits.squeeze(-1).float()


def predict(model, tokenizer, songs):
    """La danceability que BERT devine pour chaque chanson (il n'apprend rien ici)."""
    model.eval()
    predictions = pd.Series(np.nan, index=songs.index)
    with torch.inference_mode():
        for batch in make_batches(songs):
            predictions[batch] = read_batch(model, tokenizer, songs.loc[batch]).cpu().numpy()
    return predictions


# --- Entraînement ----------------------------------------------------------------
def train_bert(songs, tokenizer):
    """Fine-tune un BERT sur ces chansons. Renvoie le modèle, et son erreur à chaque passage."""
    torch.manual_seed(config.RANDOM_STATE)
    rng = np.random.default_rng(config.RANDOM_STATE)

    # 10 % des artistes sont mis de côté : ils servent à choisir le passage où BERT est le meilleur
    split = GroupShuffleSplit(n_splits=1, test_size=VALID_SIZE, random_state=config.RANDOM_STATE)
    fit_rows, valid_rows = next(split.split(songs, groups=songs[config.GROUP_COLUMN]))
    fit, valid = songs.iloc[fit_rows], songs.iloc[valid_rows]

    # num_labels=1 : on ajoute à BERT une sortie qui donne un seul nombre
    # use_kernels=False : n'utilise que le code déjà installé, sans rien télécharger de plus
    model = AutoModelForSequenceClassification.from_pretrained(config.BERT_MODEL, num_labels=1, use_kernels=False)
    # Au départ, cette sortie prédit la moyenne pour toutes les chansons, plutôt qu'un nombre au hasard
    model.classifier.weight.data.zero_()
    model.classifier.bias.data.fill_(fit[config.TARGET].mean())
    for part in [model.model.embeddings, *model.model.layers[:FROZEN_LAYERS]]:
        part.requires_grad_(False)                                # ces couches ne seront pas corrigées
    # Sans limite, PyTorch peut déborder de la carte vers la mémoire du PC, bien plus lente. Avec
    # cette limite, il réutilise la mémoire qu'il garde en réserve. Les résultats ne changent pas.
    torch.cuda.set_per_process_memory_fraction(0.85)
    model.to("cuda")

    batches = make_batches(fit)
    n_steps = EPOCHS * len(batches)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
    # La vitesse monte pendant les premiers 10 % des corrections, puis redescend jusqu'à zéro
    schedule = get_linear_schedule_with_warmup(optimizer, n_steps // 10, n_steps)
    scaler = torch.amp.GradScaler("cuda")   # évite que les petites corrections s'arrondissent à zéro sur 16 bits

    curve, best_error, best_weights = [], np.inf, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        rng.shuffle(batches)
        total = 0
        for batch in tqdm(batches, desc=f"  passage {epoch}/{EPOCHS}", leave=False):
            truth = torch.tensor(fit.loc[batch, config.TARGET].to_numpy("float32")).to("cuda")
            error = ((read_batch(model, tokenizer, fit.loc[batch]) - truth) ** 2).sum()
            scaler.scale(error / BATCH_SIZE).backward()   # calcule dans quel sens corriger BERT...
            scaler.step(optimizer)                        # ... puis le corrige
            scaler.update()
            schedule.step()
            optimizer.zero_grad()
            total += error.item()

        error_train = np.sqrt(total / len(fit))
        error_valid = root_mean_squared_error(valid[config.TARGET], predict(model, tokenizer, valid))
        print(f"  passage {epoch}/{EPOCHS} : RMSE entraînement {error_train:.4f}, validation {error_valid:.4f}", flush=True)
        curve.append({"passage": epoch, "rmse_train": error_train, "rmse_valid": error_valid})
        if error_valid < best_error:
            best_error = error_valid
            best_weights = {name: weights.cpu().clone() for name, weights in model.state_dict().items()}

    model.load_state_dict(best_weights)   # on revient au meilleur passage
    curve = pd.DataFrame(curve)
    curve["gardé"] = curve["rmse_valid"] == best_error
    return model, curve


# --- Les 6 BERT : le cross-fitting -----------------------------------------------
def load_previous(songs):
    """Les résultats déjà enregistrés, pour reprendre un calcul interrompu. Sinon, des tables vides."""
    if config.LYRICS_BERT_FINETUNED_PATH.exists():
        return pd.read_parquet(config.LYRICS_BERT_FINETUNED_PATH), pd.read_csv(SCORES_PATH), pd.read_csv(CURVES_PATH)
    predictions = songs[["track_id"]].assign(bert=0, bert_finetuned=np.nan)   # 0 : pas encore prédite
    return predictions, None, None


def finetune_all(songs, tokenizer):
    """Fine-tune les 6 BERT l'un après l'autre. Chacun prédit les chansons qu'il n'a jamais vues."""
    predictions, scores, curves = load_previous(songs)

    for number, (train, evaluated) in enumerate(make_pairs(songs), 1):
        target = "test" if number == 6 else f"pli {number}"
        print_section(f"BERT {number} sur 6 : prédit le {target}")
        if number in predictions["bert"].values:
            print("Déjà fait")
            continue

        # Un instrumental n'a pas de paroles : BERT ne peut ni s'entraîner dessus, ni le prédire
        train, sung = train[train["lyrics_clean"] != ""], evaluated[evaluated["lyrics_clean"] != ""]
        model, curve = train_bert(train, tokenizer)
        guess = predict(model, tokenizer, sung)
        predictions.loc[evaluated.index, "bert"] = number
        predictions.loc[sung.index, "bert_finetuned"] = guess

        if number < 6:   # pas d'erreur sur le test : il est réservé à la baseline et au modèle final
            # Comparé à une prédiction sans modèle : la moyenne du train, pour toutes les chansons
            truth, mean = sung[config.TARGET], np.full(len(sung), train[config.TARGET].mean())
            score = {"bert": number, "prédit": target, "chansons lues": len(train), "chansons prédites": len(sung),
                     "RMSE": root_mean_squared_error(truth, guess),
                     "RMSE de la moyenne": root_mean_squared_error(truth, mean), "R²": r2_score(truth, guess)}
            print(f"  sur les {len(sung)} chansons du {target} : RMSE {score['RMSE']:.4f}, R² {score['R²']:.3f}", flush=True)
            scores = pd.concat([scores, pd.DataFrame([score])], ignore_index=True)
        curves = pd.concat([curves, curve.assign(bert=number)], ignore_index=True)

        if number == 6:   # le modèle final
            model.save_pretrained(config.BERT_FINETUNED_DIR)
            tokenizer.save_pretrained(config.BERT_FINETUNED_DIR)
        del model
        torch.cuda.empty_cache()   # libère la carte avant le BERT suivant

        # Enregistré après chaque BERT : si le calcul s'arrête, on ne perd que celui en cours
        scores.to_csv(SCORES_PATH, index=False)
        curves.to_csv(CURVES_PATH, index=False)
        predictions.to_parquet(config.LYRICS_BERT_FINETUNED_PATH, index=False)

    return predictions, scores, curves


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    config.TEXT_MINING_DIR.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() and not config.LYRICS_BERT_FINETUNED_PATH.exists():
        raise RuntimeError("Il faut une carte graphique NVIDIA pour entraîner BERT. "
                           "Sinon, récupère data/6_text_mining/lyrics_bert_finetuned.parquet sur GitHub.")

    tokenizer = AutoTokenizer.from_pretrained(config.BERT_MODEL)
    predictions, scores, curves = finetune_all(load_songs(tokenizer), tokenizer)

    print_section("Résultats des BERT 1 à 5, sans XGBoost")
    print_table(scores.set_index("bert"), "Erreur sur les chansons que chaque BERT n'a jamais vues", decimals=4)
    viz.render_table(scores, config.TEXT_MINING_DIR, "bert_finetuned_scores.png", decimals=4)
    viz.plot_finetuning(curves, config.TEXT_MINING_DIR)
    viz.plot_cross_fitting(config.TEXT_MINING_DIR)
    print(f"Prédictions : {len(predictions)} morceaux, dont {predictions['bert_finetuned'].isna().sum()} vides (instrumentaux)")
    print(f"Prédictions -> {config.LYRICS_BERT_FINETUNED_PATH.relative_to(config.ROOT)}")
