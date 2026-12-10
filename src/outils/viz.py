"""Fonctions de visualisation (matplotlib).

Chaque fonction reçoit le dossier où enregistrer sa figure (`out_dir`).
"""
import matplotlib

matplotlib.use("Agg")  # pas d'interface graphique requise
import matplotlib.pyplot as plt

from outils import config
from outils.display import format_value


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
