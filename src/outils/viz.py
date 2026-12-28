"""Fonctions de visualisation (matplotlib).

Chaque fonction reçoit le dossier où enregistrer sa figure (`out_dir`).
"""
import matplotlib

matplotlib.use("Agg")  # pas d'interface graphique requise
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.ticker import MultipleLocator, PercentFormatter
from wordcloud import WordCloud

from outils import config
from outils.display import DEFAULT_DECIMALS, format_value

BLUE, GREY, RED = "#2b6cb0", "#a0aec0", "#c53030"


def _save(fig, out_dir, filename):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")  # "tight" : rien n'est coupé sur les bords
    plt.close(fig)
    print(f"  figure -> {path.relative_to(config.ROOT)}")


# --- Tableau ------------------------------------------------------------------
def render_table(df, out_dir, filename, decimals=DEFAULT_DECIMALS, row_height=1):
    """Enregistre un DataFrame sous forme d'image (même format que dans le terminal).
    row_height : 2 donne des lignes deux fois plus hautes, plus faciles à lire dans un grand tableau."""
    text = df.map(lambda v: format_value(v, decimals))  # chaque cellule mise en forme, comme dans le terminal

    fig, ax = plt.subplots(figsize=(12, 0.4 * len(df) + 1))
    ax.axis("off")
    table = ax.table(cellText=text.values, colLabels=list(df.columns), loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(list(range(len(df.columns))))  # largeur adaptée au texte
    table.scale(1, row_height)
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

    fig, ax = plt.subplots(figsize=(7, 4))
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

    fig, ax = plt.subplots(figsize=(7, 5))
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


def plot_importance(importance, out_dir):
    """L'importance de chaque variable dans le modèle final, en %. La couleur montre d'où vient la variable."""
    rows = importance.iloc[::-1]   # barh dessine de bas en haut : la plus importante finit en haut
    colors = {"Baseline": GREY, "Paroles": BLUE, "Graphe": RED}

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for source, color in colors.items():
        part = rows["source"] == source
        ax.barh(np.flatnonzero(part), rows.loc[part, "importance (%)"], color=color, label=source)
    for i, value in enumerate(rows["importance (%)"]):
        ax.text(value + 0.5, i, f"{value:.1f}", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), rows["variable"])
    ax.set_xlabel("Importance dans le modèle final (%)")
    ax.margins(x=0.08)
    ax.legend(loc="lower right")
    _save(fig, out_dir, "variable_importance.png")


def plot_enriched_models(performances, out_dir):
    """RMSE, MAE et R² en CV de chaque modèle, avec la baseline en ligne de référence.
    Des points et non des barres : les écarts sont petits, l'axe ne part donc pas de zéro."""
    data = performances.sort_values("cv_rmse_mean").reset_index(drop=True)  # meilleur modèle en haut
    baseline = data[data["model"].str.startswith("A.")].iloc[0]
    # Couleur selon le type de modèle : A en noir, B en bleu, C en gris
    colors = data["model"].str[0].map({"A": "black", "B": BLUE, "C": GREY})
    titles = {"rmse": "RMSE (plus bas = mieux)", "mae": "MAE (plus bas = mieux)", "r2": "R² (plus haut = mieux)"}

    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5), sharey=True)
    for ax, (metric, title) in zip(axes, titles.items()):
        ax.axvline(baseline[f"cv_{metric}_mean"], color=RED, ls="--", lw=1.2, label="baseline")
        ax.scatter(data[f"cv_{metric}_mean"], data.index, color=colors, s=55, zorder=3)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
        ax.locator_params(axis="x", nbins=5)  # peu de graduations : elles ne se chevauchent pas
    axes[0].set_yticks(data.index, data["model"])
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left")
    fig.suptitle("Performance moyenne en validation croisée (5 plis du train)")
    _save(fig, out_dir, "models_cv_scores.png")


def plot_feature_gains(ranking, fold_scores, out_dir):
    """Gain de RMSE en CV de chaque variable ajoutée seule à la baseline : la moyenne en barre
    et les 5 plis en points (bleu : gain stable, gris : non concluant)."""
    colors = ranking["status"].map({"stable": BLUE, "non concluant": GREY})
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(ranking.index, ranking["gain_cv_rmse_mean"], height=0.6, color=colors)

    for position, feature in enumerate(ranking["feature"]):
        fold_gains = fold_scores.loc[fold_scores["model"] == f"C. + {feature}", "gain_rmse"]
        heights = position + np.linspace(-0.2, 0.2, len(fold_gains))  # plis légèrement décalés : aucun point caché
        ax.scatter(fold_gains, heights, s=28, color="black", edgecolor="white", zorder=3)

    ax.axvline(0, color="black", lw=1)
    ax.margins(x=0.05)
    ax.use_sticky_edges = False  # laisse une marge à gauche de zéro, pour voir la ligne
    ax.set_yticks(ranking.index, ranking["feature"])
    ax.invert_yaxis()  # le plus grand gain en haut
    ax.set_title("Gain de RMSE de chaque variable ajoutée seule à la baseline")
    ax.set_xlabel("baisse de la RMSE en validation croisée (positif = mieux)")
    # Légende faite à la main : une couleur absente du graphique n'y est pas mise
    for status, color in {"stable": BLUE, "non concluant": GREY}.items():
        if (ranking["status"] == status).any():
            ax.barh(0, 0, color=color, label=f"gain moyen, {status}")
    ax.scatter([], [], s=28, color="black", label="un pli")
    ax.legend(loc="lower right")
    _save(fig, out_dir, "feature_gains.png")


# Axe de la figure des textes. Il ne part pas de 0 : les RMSE vont de 0,123 à 0,136, et leurs barres auraient
# presque la même longueur. À baisser si un modèle descend sous 0,115.
RMSE_AXIS = (0.115, 0.139)
# Les deux dessins de ces figures : le modèle de départ -> son titre. baseline_vs_graph.py donne les siens
TEXT_PANELS = {"baseline": "Baseline", "+ 10 var.": "Baseline + 10 variables"}


def plot_texts_rmse(summary, out_dir, filename="texts_rmse.png", panels=TEXT_PANELS):
    """RMSE de chaque texte, en validation croisée et sur le test. À gauche : la baseline, sans texte puis
    avec chaque texte. À droite : la même chose avec les 10 variables des paroles.
    summary : le tableau « summary » de baseline_vs_texts.py, ou de baseline_vs_graph.py (graphe au lieu de texte)."""
    rows = np.arange(len(summary))
    added = summary.iloc[:, 0]   # la 1re colonne : ce qui est ajouté au modèle
    names = [added[0]] + [f"+ {text}" for text in added[1:]]

    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(14, 1 + 0.6 * len(summary)))
    for ax, (model, title) in zip(axes, panels.items()):
        for score, label, color, shift in [("RMSE CV", "en CV", BLUE, -0.2), ("RMSE test", "sur le test", GREY, 0.2)]:
            bars = ax.barh(rows + shift, summary[f"{model} : {score}"], height=0.38, color=color, label=f"RMSE {label}")
            ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9,
                         bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})   # le trait ne passe pas sur le chiffre
            # Le niveau de la baseline : une barre qui s'arrête avant le trait de sa couleur fait mieux qu'elle
            ax.axvline(summary[f"baseline : {score}"][0], color=color, ls="--", lw=1.3, zorder=0, label=f"baseline {label}")

        ax.set_yticks(rows, names)
        ax.set_ylim(len(summary) - 0.4, -0.6)   # la première ligne du tableau en haut
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_xlim(RMSE_AXIS)
    fig.supxlabel(f"RMSE (l'axe commence à {RMSE_AXIS[0]}, pas à 0)", fontsize=10)
    # Titre et légende au-dessus du graphique : ils ne cachent aucune barre
    fig.legend(handles=[*axes[0].containers, *axes[0].lines], loc="lower center", bbox_to_anchor=(0.5, 1), ncols=4,
               frameon=False, title="RMSE de chaque modèle (plus la barre est courte, mieux c'est)", title_fontsize=13)
    _save(fig, out_dir, filename)


def plot_versions(rmse, reference, best, title, filename, out_dir, apart=None, panels=TEXT_PANELS, kind="texte"):
    """La RMSE de chaque version d'un même texte, de la plus grande à la plus petite. À gauche : ajoutée à la
    baseline. À droite : ajoutée à la baseline + les 10 variables.
    rmse : une ligne par version, une colonne par modèle. reference : la même chose, sans texte.
    best : la version gardée, marquée par un gros point.
    apart : un autre modèle (le BERT fine-tuné), en rouge et sans ligne : ce n'est pas une version réduite.
    kind : « texte », ou « graphe » pour DeepWalk."""
    points = rmse if apart is None else pd.concat([rmse, apart])
    kept = list(points.index).index(best)
    # Le nom court de chaque version : ce qui est entre parenthèses, « Doc2Vec (12 colonnes) » -> « 12 colonnes »
    names = [name.split("(")[-1].rstrip(")") for name in points.index]

    # Le trait « sans texte » est à la même hauteur dans les deux dessins, avec la même échelle : les distances
    # à ce trait se comparent donc d'un dessin à l'autre
    gaps = points - reference.iloc[0]
    low, high = min(gaps.min().min(), 0) - 0.0012, max(gaps.max().max(), 0) + 0.0012

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, (model, name) in zip(axes, panels.items()):
        without_text = reference[model].iloc[0]
        ax.axhline(without_text, color="black", ls="--", lw=1.3, label=f"sans {kind}")
        ax.text(1.01, without_text, f"{without_text:.4f}", transform=ax.get_yaxis_transform(), va="center")   # au bout du trait
        ax.plot(range(len(rmse)), rmse[model], "o-", color=BLUE, lw=2, ms=6, label=f"avec le {kind}")
        ax.plot(kept, rmse.loc[best, model], "o", color=BLUE, ms=12, label="version gardée")
        if apart is not None:
            ax.plot(len(rmse), apart[model].iloc[0], "D", color=RED, ms=9, label=apart.index[0])
        for i, value in enumerate(points[model]):   # le chiffre est du côté opposé au trait, pour ne pas le toucher
            ax.annotate(f"{value:.4f}", (i, value), xytext=(0, 11 if value > without_text else -20), ha="center",
                        textcoords="offset points", fontsize=10,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})

        ax.set_title(name, fontsize=12)
        ax.set_xticks(range(len(names)), ["\n".join(text.replace(", ", "\n").rsplit(" ", 1)) for text in names])
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_ylim(without_text + low, without_text + high)
        ax.yaxis.set_major_locator(MultipleLocator(0.001))   # une graduation tous les 0,001
        ax.yaxis.set_major_formatter("{x:.3f}")
        ax.set_xlabel(f"Version du {kind}")
        ax.set_ylabel("RMSE en validation croisée")
        ax.grid(axis="y", color="#e2e8f0", lw=0.8)
        ax.set_axisbelow(True)   # le quadrillage passe derrière la courbe

    # Titre et légende au-dessus des graphiques : ils ne cachent aucun point
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1), ncols=4, frameon=False,
               title=f"{title} : RMSE selon la version du {kind}", title_fontsize=14)
    _save(fig, out_dir, filename)


def plot_pca_components(variances, shares, out_dir):
    """Combien de nombres la PCA garde-t-elle ? Un graphique par vecteur : la part de la variance gardée
    avec 1, 2, 3… composantes. Les pointillés partent de chaque seuil (90 %, 80 %), vont jusqu'à la
    courbe, puis descendent jusqu'au nombre de composantes gardées."""
    fig, axes = plt.subplots(1, len(variances), sharey=True, squeeze=False, figsize=(5.5 * len(variances), 4.2))
    for ax, (vector, variance) in zip(axes[0], variances.items()):
        # Comme scikit-learn : on garde les premières composantes, jusqu'à dépasser le seuil
        kept = [(variance <= share).sum() + 1 for share in shares]

        ax.plot(range(1, len(variance) + 1), variance, color=BLUE, lw=2)
        for share, n in zip(shares, kept):
            ax.plot([0, n, n], [share, share, 0], color=GREY, ls="--", lw=1.3)
            ax.plot(n, variance[n - 1], "o", color=BLUE)

        ax.set_xticks([0, *kept, len(variance)])   # l'axe montre directement les nombres gardés
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 0.9, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlim(0, len(variance))
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{vector} : {len(variance)} nombres", loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("Nombre de composantes gardées")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Part de la variance gardée")
    _save(fig, out_dir, "pca_components.png")


# --- Figures des paroles (parties 5 et 6) ---------------------------------------
def plot_word_cloud(counts, out_dir):
    """Les 50 mots les plus fréquents : plus un mot est grand, plus il revient souvent. La couleur ne veut rien dire."""
    cloud = WordCloud(width=1600, height=800, background_color="white", random_state=config.RANDOM_STATE)
    cloud.generate_from_frequencies(dict(counts.most_common(50)))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    _save(fig, out_dir, "word_cloud.png")


def plot_tfidf_coverage(coverage, sizes, chosen, out_dir):
    """Pourquoi garder `chosen` mots dans le TF-IDF ? La part du texte couverte par les 1, 2, 3… mots les
    plus fréquents du train. Les points sont les tailles du tableau max_features_choice."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(coverage) + 1), coverage, color=BLUE, lw=2)
    for size in sizes:
        color, weight = (RED, "bold") if size == chosen else (BLUE, "normal")
        ax.plot(size, coverage[size - 1], "o", color=color, ms=9 if size == chosen else 5)
        ax.annotate(f"{format_value(size)} mots : {coverage[size - 1]:.0%}", (size, coverage[size - 1]), xytext=(8, -14),
                    textcoords="offset points", fontsize=9, color=color, fontweight=weight,
                    ha="right" if size == len(coverage) else "left",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))   # fond blanc : le trait rouge passe derrière
    ax.plot([0, chosen, chosen], [coverage[chosen - 1]] * 2 + [0], color=RED, ls="--", lw=1.3)   # du seuil à la courbe

    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(0, len(coverage) * 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Nombre de mots gardés, du plus fréquent au plus rare")
    ax.set_ylabel("Part du texte couverte")
    ax.set_title(f"TF-IDF : {format_value(chosen)} mots couvrent {coverage[chosen - 1]:.0%} du texte", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out_dir, "tfidf_coverage.png")


def plot_finetuning(curves, out_dir):
    """Erreur de chaque BERT à chaque passage sur les chansons : entraînement en gris, validation
    en bleu. Le rond rouge montre le passage gardé, celui qui a la plus petite erreur de validation."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for number, curve in curves.groupby("bert"):
        first = number == curves["bert"].min()   # une seule entrée par couleur dans la légende
        ax.plot(curve["passage"], curve["rmse_train"], color=GREY, marker="o", ms=4, label="entraînement" if first else None)
        ax.plot(curve["passage"], curve["rmse_valid"], color=BLUE, marker="o", ms=4, label="validation" if first else None)
    kept = curves[curves["gardé"]]
    ax.scatter(kept["passage"], kept["rmse_valid"], facecolors="none", edgecolors=RED, s=110, zorder=3, label="passage gardé")
    ax.set_xticks(sorted(curves["passage"].unique()))
    ax.set_title("Fine-tuning : erreur de chaque BERT à chaque passage")
    ax.set_xlabel("passage sur les chansons d'entraînement")
    ax.set_ylabel("RMSE de la danceability")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, out_dir, "bert_finetuned_curves.png")


def plot_cross_fitting(out_dir):
    """Schéma du cross-fitting : les chansons que chaque BERT apprend, et celles dont il devine le score.
    En haut, ce qui se passerait avec un seul BERT. En bas, nos six BERT."""
    groups = ["train : pli 1", "train : pli 2", "train : pli 3", "train : pli 4", "train : pli 5", "test"]
    one_bert = {"un seul BERT": ["apprend et devine"] * 5 + ["devine"]}

    six_berts = {}
    for number in range(1, 7):
        six_berts[f"BERT {number}"] = ["apprend"] * 5 + [""]
        six_berts[f"BERT {number}"][number - 1] = "devine"   # le groupe que ce BERT n'a jamais vu
    six_berts["→ score donné à XGBoost"] = [f"par BERT {number}" for number in range(1, 7)]

    colors = {"apprend et devine": to_rgba(RED, 0.45), "apprend": to_rgba(GREY, 0.35), "": "white"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.4), height_ratios=[2, 8])
    for ax, rows, title in [
        (axes[0], one_bert, "Avec un seul BERT : il devine le train en connaissant déjà les réponses"),
        (axes[1], six_berts, "Avec le cross-fitting : chaque chanson est devinée par un BERT qui ne l'a jamais vue"),
    ]:
        texts = list(rows.values())
        table = ax.table(cellText=texts, rowLabels=list(rows), colLabels=groups, cellLoc="center", bbox=[0, 0, 1, 1],
                         cellColours=[[colors.get(text, to_rgba(BLUE, 0.45)) for text in row] for row in texts])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        for cell in table.get_celld().values():
            cell.set(edgecolor="white", linewidth=3)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        ax.axis("off")
    _save(fig, out_dir, "cross_fitting.png")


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

