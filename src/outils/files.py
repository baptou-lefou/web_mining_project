"""Fichiers : vérifier qu'un fichier existe avant de le lire, et enregistrer un tableau."""
from outils import config, viz
from outils.display import DEFAULT_DECIMALS, print_table


def check_file(path, script):
    """Arrête le programme si un fichier n'existe pas encore, et dit quel script le produit."""
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path.relative_to(config.ROOT)}. "
                                f"Lance d'abord : uv run python src/{script}")


def save_table(df, title, out_dir, name, decimals=DEFAULT_DECIMALS, row_height=1):
    """Affiche un tableau dans le terminal, puis l'enregistre en CSV et en image.

    name : le nom des deux fichiers, sans l'extension.
    decimals : pour le terminal et l'image. Le CSV garde tous les chiffres."""
    print_table(df.set_index(df.columns[0]), title, decimals)   # la 1re colonne sert de nom aux lignes
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    viz.render_table(df, out_dir, f"{name}.png", decimals, row_height)
