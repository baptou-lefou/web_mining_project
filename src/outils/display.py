"""Affichage dans le terminal : en-têtes de parties et tableaux lisibles.

Les tableaux passent par tabulate afin d'être bien affichés dans le terminal 
"""
import sys

import numpy as np
import pandas as pd

# Sortie en UTF-8 (accents, bordures des tableaux)
sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_DECIMALS = 2  # 2 décimales par défaut pour les nombres réels


def print_part(title):
    """Grand en-tête, affiché avant chaque partie de code (p1,...)."""
    line = "=" * 60
    print(f"\n\n{line}\n  {title}\n{line}")


def print_section(title):
    """Petit en-tête, pour les sous-parties."""
    print(f"\n--- {title} " + "-" * max(3, 56 - len(title))) # Permet de toujours avoir la même longueur de tirets


def format_value(v, decimals=DEFAULT_DECIMALS):
    """Met une valeur en forme : séparateur de milliers pour les entiers,
    `decimals` décimales pour les réels, "NaN" pour une valeur manquante."""
    if isinstance(v, (bool, np.bool_)): # Si la variable à une valeur booléene python ou numpy, ca renvoie un string pour l'affichage
        return str(v)
    if isinstance(v, (int, np.integer)): # Si la variable est à une valeure entier, ca sépare les milliers 
        return f"{v:,}".replace(",", " ")  # 114000 -> "114 000"
    if isinstance(v, (float, np.floating)):  # Si la variable est une valeur décimale 
        if np.isnan(v):
            return "NaN"
        if v.is_integer() and abs(v) >= 1000:
            return f"{int(v):,}".replace(",", " ")  # 114000.0 -> "114 000"
        return f"{v:,.{decimals}f}".replace(",", " ")  # 228029.153114 -> "228 029.153"
    return str(v)


def print_table(data, title, decimals=DEFAULT_DECIMALS):
    """Affiche un DataFrame (ou une Series) sous forme de tableau encadré.
    decimals : nombre de décimales des réels (ex. 4 pour comparer des RMSE)."""
    if isinstance(data, pd.Series): # Permet de convertir une série en dataframe
        df = data.to_frame()
    else:
        df = data

    text = pd.DataFrame(index=df.index)  # le tableau mis en forme, en texte
    align = ["left"]                     # alignement de chaque colonne (l'index à gauche)

    for col in df.columns:
        # Chaque cellule est convertie en texte, avec le bon format
        text[col] = [format_value(v, decimals) for v in df[col]]

        # Nombres alignés à droite, texte à gauche
        if pd.api.types.is_numeric_dtype(df[col]):
            align.append("right")
        else:
            align.append("left")

    print(f"\n{title}")
    # disable_numparse : tabulate ne doit pas reformater nos nombres déjà mis en forme
    # Transforme en affichage markdown (tablefmt="rounded_outline" => bordures arrondies )
    print(text.to_markdown(tablefmt="rounded_outline", disable_numparse=True, colalign=align))
