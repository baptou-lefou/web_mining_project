"""Fonctions de visualisation (matplotlib).

Chaque fonction reçoit le dossier où enregistrer sa figure (`out_dir`).
"""
import matplotlib

matplotlib.use("Agg")  # pas d'interface graphique requise
import matplotlib.pyplot as plt
import numpy as np

from outils import config
from outils.display import format_value

BLUE, GREY, RED = "#2b6cb0", "#a0aec0", "#c53030"


def _save(fig, out_dir, filename):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")  # "tight" : rien n'est coupé sur les bords
    plt.close(fig)
    print(f"  figure -> {path.relative_to(config.ROOT)}")


# --- Tableau ------------------------------------------------------------------
def render_table(df, out_dir, filename):
    """Enregistre un DataFrame sous forme d'image (même format que dans le terminal)."""
    text = df.map(format_value)  # chaque cellule mise en forme, comme dans le terminal

    fig, ax = plt.subplots(figsize=(12, 0.4 * len(df) + 1))
    ax.axis("off")
    table = ax.table(cellText=text.values, colLabels=list(df.columns), loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(list(range(len(df.columns))))  # largeur adaptée au texte
    _save(fig, out_dir, filename)


# --- Figures de l'exploration du brut -------------------------------------------------
def plot_target_distribution(df, out_dir):
    """Histogramme de la danceability, avec sa moyenne."""
    target = df[config.TARGET]
    n_zero = (target == 0).sum()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(target, bins=50, color=BLUE, edgecolor="white")
    ax.axvline(target.mean(), color="black", ls=":", label=f"moyenne = {target.mean():.2f}") #Lignes verticales avec la moyenne
    ax.set_title(f"Distribution de la danceability ({n_zero} morceaux à 0 exactement)")
    ax.set_xlabel("danceability")
    ax.set_ylabel("nombre de lignes")
    ax.legend()
    _save(fig, out_dir, "target_distribution.png")


def plot_duration_distribution(df, out_dir):
    """Histogramme des durées en minutes, avec les seuils 20 s et 1 h."""
    minutes = df["duration_ms"] / 60000
    n_short = (df["duration_ms"] < config.MIN_DURATION_MS).sum()
    n_long = (df["duration_ms"] > config.MAX_DURATION_MS).sum()

    fig, ax = plt.subplots(figsize=(7, 4))
    # 60 intervalles de 0.1 à 100 minutes, de même largeur sur l'axe log
    # (la ligne à 0 ms n'apparaît pas, mais elle est comptée sous le seuil de 20 s)
    ax.hist(minutes, bins=np.logspace(-1, 2, 60), color=BLUE, edgecolor="white")
    ax.set_xscale("log")
    ax.set_yscale("log")  # comptes en log : les quelques lignes au-delà des seuils restent visibles
    ax.axvline(config.MIN_DURATION_MS / 60000, color=RED, ls="--", label=f"seuil 20 s : {n_short} lignes en dessous")
    ax.axvline(config.MAX_DURATION_MS / 60000, color=RED, ls=":", label=f"seuil 1 h : {n_long} lignes au-dessus")
    ax.set_xlim(0.1, 100)
    ax.set_ylim(0.5, 1e6)  # haut de l'axe relevé : place pour la légende
    ax.set_title("Durée des morceaux (axes en échelle log)")
    ax.set_xlabel("durée (minutes)")
    ax.set_ylabel("nombre de lignes")
    ax.legend(loc="upper right")
    _save(fig, out_dir, "duration.png")


def plot_genres_per_track(df, out_dir):
    """Nombre de morceaux selon le nombre de genres de leur track_id."""
    genres_per_id = df.groupby("track_id")["track_genre"].nunique()  # nombre de genres de chaque track_id
    counts = genres_per_id.value_counts().sort_index()                # combien de track_id ont 1, 2, 3... genres

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index.astype(str), counts.values, color=BLUE)
    ax.bar_label(bars)  # nombre écrit au-dessus de chaque barre
    ax.set_title("Nombre de genres par track_id")
    ax.set_xlabel("genres associés au même morceau")
    ax.set_ylabel("nombre de morceaux")
    _save(fig, out_dir, "genres_per_track.png")


def plot_genre_danceability(df, out_dir):
    """Danceability médiane des 10 genres les plus bas et des 10 plus hauts."""
    median = df.groupby("track_genre")[config.TARGET].median().sort_values()
    lowest = median.head(10)
    highest = median.tail(10)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(lowest.index, lowest.values, color=GREY)
    ax.barh(highest.index, highest.values, color=BLUE)
    ax.axvline(df[config.TARGET].median(), color=RED, ls="--", label="médiane globale")
    ax.set_title("Danceability médiane par genre (10 plus bas / 10 plus hauts)")
    ax.set_xlabel("danceability médiane")
    ax.legend()
    _save(fig, out_dir, "genre_danceability.png")


# --- Figures des expériences ---------------------------------------------------
def plot_model_comparison(summary, out_dir):
    """RMSE de chaque modèle : moyenne en CV et sur le test."""
    data = summary.set_index("model") #Prends la colonne des noms de modèle comme index
    fig, ax = plt.subplots(figsize=(8, 4))
    data[["cv_rmse_mean", "test_rmse"]].plot.barh(
        ax=ax, color=[BLUE, GREY])
    ax.invert_yaxis()  # meilleur modèle en haut
    ax.set_title("Comparaison des modèles")
    ax.set_ylabel("")  # pas de titre "model" ajouté par pandas
    ax.set_xlabel("RMSE")
    ax.legend(["RMSE en CV", "RMSE sur le test"])
    _save(fig, out_dir, "model_comparison.png")


def plot_best_model_diagnostics(predictions, best_name, out_dir):
    """Meilleur modèle sur le test : prédit contre réel, puis distribution des erreurs."""
    y_true = predictions["y_true"]
    y_pred = predictions[best_name]
    errors = y_true - y_pred
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.scatter(y_true, y_pred, s=5, alpha=0.3, color=BLUE)
    ax1.plot([0, 1], [0, 1], color=RED, ls="--")  # prédiction parfaite
    ax1.set(title=f"{best_name} : prédit contre réel",
            xlabel="danceability réelle", ylabel="danceability prédite")

    ax2.hist(errors, bins=40, color=BLUE)
    ax2.axvline(0, color=RED, ls="--")  # erreur nulle
    ax2.set(title=f"Erreurs (écart-type = {errors.std():.3f})",
            xlabel="erreur", ylabel="nombre de morceaux")
    _save(fig, out_dir, "best_model_diagnostics.png")


# --- Figures des paroles (partie 4) ---------------------------------------------
def plot_lyrics_correlations(summary, out_dir):
    """Corrélation de Spearman de chaque métrique des paroles avec la danceability
    (bleu : positive, rouge : négative), la plus forte en haut."""
    names = summary["métrique"]
    values = summary["Spearman avec la danceability"]
    colors = [BLUE if value > 0 else RED for value in values]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(names, values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.invert_yaxis()  # la plus forte en haut
    ax.set_title("Métriques des paroles : corrélation de Spearman avec la danceability")
    ax.set_xlabel("corrélation de Spearman")
    _save(fig, out_dir, "lyrics_correlations.png")


def plot_words_per_document(n_words, out_dir):
    """Histogramme du nombre de mots par document (paroles d'un morceau chanté).
    Axe des mots en échelle log : de quelques mots à plusieurs milliers."""
    bins = np.logspace(0, np.log10(n_words.max()), 60)  # 60 classes régulières en échelle log
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(n_words, bins=bins, color=BLUE)
    ax.set_xscale("log")
    ax.axvline(n_words.median(), color="black", ls=":", label=f"médiane = {n_words.median():.0f} mots")
    ax.set_title(f"Nombre de mots par document ({len(n_words):,} morceaux chantés)".replace(",", " "))
    ax.set_xlabel("nombre de mots (échelle log)")
    ax.set_ylabel("nombre de morceaux")
    ax.legend()
    _save(fig, out_dir, "words_per_document.png")


def plot_document_frequency(doc_freq, n_docs, min_df, max_df, out_dir):
    """Histogramme de la fréquence documentaire des termes (nombre de documents qui
    contiennent chaque terme), avec les deux seuils du filtre. Axes en échelle log :
    beaucoup de termes très rares, quelques termes présents presque partout."""
    bins = np.logspace(0, np.log10(doc_freq.max()), 60)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(doc_freq, bins=bins, color=BLUE)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(min_df, color=RED, ls="--", label=f"min_df = {min_df} documents")
    ax.axvline(max_df * n_docs, color=RED, ls=":", label=f"max_df = {max_df:.0%} des documents")
    n_text = f"{n_docs:,}".replace(",", " ")  # séparateur de milliers : une espace
    ax.set_title(f"Fréquence documentaire des termes (train : {n_text} documents)")
    ax.set_xlabel("nombre de documents qui contiennent le terme (échelle log)")
    ax.set_ylabel("nombre de termes (échelle log)")
    ax.legend()
    _save(fig, out_dir, "document_frequency.png")

