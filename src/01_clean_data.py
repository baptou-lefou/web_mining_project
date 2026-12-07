import os
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "data/raw_dataset_spotify.csv"
SAMPLE_SIZE = 10000
N_BINS = 50
RANDOM_STATE = 42

# Colonnes obligatoires (sans NaN) et colonnes conservées pour les modèles
REQUIRED_COLUMNS = [
    "track_id",
    "artists",
    "track_name",
    "album_name",
    "duration_ms",
    "explicit",
    "track_genre",
    "danceability",
]

def clean_dataset():

    # Chargement du dataset initial
    df = pd.read_csv(RAW_PATH)
    print(f"Initial number of rows: {len(df)}")

    # 1. Suppression de l'index inutile
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")

    # 2. Suppression des lignes avec des valeurs manquantes importantes
    df = df.dropna(subset=REQUIRED_COLUMNS)

    # 3. Suppression des doublons sur l'identifiant Spotify
    df = df.drop_duplicates(subset=["track_id"], keep="first")

    # 4. Suppression des doublons sur le titre et l'artiste
    df["_norm_key"] = (
        df["track_name"].astype(str).str.lower().str.strip()
        + "||"
        + df["artists"].astype(str).str.lower().str.strip()
    )
    df = df.drop_duplicates(subset=["_norm_key"], keep="first").drop(columns=["_norm_key"])

    # 5. Suppression des morceaux trop courts
    df = df[df["duration_ms"] >= 20000]

    # 6. Vérification des valeurs de danceability
    df = df[(df["danceability"] >= 0.0) & (df["danceability"] <= 1.0)]

    df = df.reset_index(drop=True)
    print(f"Clean dataset: {len(df)} rows")

    if len(df) < SAMPLE_SIZE:
        raise ValueError(f"Not enough rows to create a sample of {SAMPLE_SIZE}.")

    # 7. Découpage de la danceability en 50 groupes (quantiles de même effectif)
    df["_danceability_bin"] = pd.qcut(
        df["danceability"], q=N_BINS, labels=False, duplicates="drop"
    )

    # 8. Échantillonnage stratifié de 10 000 morceaux
    # La répartition de la danceability sur les 50 groupes est conservée
    df_sample, _ = train_test_split(
        df,
        train_size=SAMPLE_SIZE,
        stratify=df["_danceability_bin"],
        random_state=RANDOM_STATE,
    )
    df_sample = df_sample.drop(columns=["_danceability_bin"]).reset_index(drop=True)

    # 9. Premier fichier : échantillon nettoyé complet
    os.makedirs("data", exist_ok=True)
    df_sample.to_csv("data/clean_dataset_spotify.csv", index=False)

    # 10. Deuxième fichier : colonnes pour les modèles, sans renommage,
    # avec la danceability en dernière colonne
    df_model = df_sample[REQUIRED_COLUMNS]
    df_model.to_csv("data/dataset_model_input_spotify.csv", index=False)

    # 11. Bilan final
    print("\nFile creation completed!")
    print(f"Full sample: {len(df_sample)} rows")
    print(f"Modeling dataset: {len(df_model)} rows")
    print(f"Modeling columns: {df_model.columns.tolist()}")


if __name__ == "__main__":
    clean_dataset()