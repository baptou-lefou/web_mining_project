import os
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "data/raw_spotify.csv"  # Ton fichier brut Kaggle (non poussé sur GitHub)
SAMPLE_SIZE = 3500
RANDOM_STATE = 42


def clean_dataset():
    df = pd.read_csv(RAW_PATH)
    print(f"Lignes brutes initiales : {len(df)}")

    # 1. Suppression de l'index inutile et des valeurs manquantes critiques
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    df = df.dropna(subset=["track_id", "track_name", "artists", "danceability", "track_genre"])

    # 2. Déduplication sur l'ID Spotify
    df = df.drop_duplicates(subset=["track_id"], keep="first")

    # 3. Déduplication sur (titre + artiste normalisés) pour éviter les versions album/single en double
    df["_norm_key"] = (
        df["track_name"].astype(str).str.lower().str.strip()
        + "||"
        + df["artists"].astype(str).str.lower().str.strip()
    )
    df = df.drop_duplicates(subset=["_norm_key"], keep="first").drop(columns=["_norm_key"])

    # 4. Filtrage des pistes aberrantes (< 30 secondes) et valeurs hors bornes
    df = df[df["duration_ms"] >= 30000]
    df = df[(df["danceability"] >= 0.0) & (df["danceability"] <= 1.0)]
    df = df.reset_index(drop=True)
    print(f"Morceaux uniques propres : {len(df)}")

    # 5. Sous-échantillonnage stratifié par genre (volume raisonnable pour le scraping)
    df_sample, _ = train_test_split(
        df,
        train_size=SAMPLE_SIZE,
        stratify=df["track_genre"],
        random_state=RANDOM_STATE,
    )
    df_sample = df_sample.reset_index(drop=True)

    # 6. Découpage définitif Train (80%) / Test (20%) figé pour tout le projet
    train_df, test_df = train_test_split(
        df_sample,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    os.makedirs("data", exist_ok=True)
    df_sample.to_csv("data/spotify_sample_clean.csv", index=False)
    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)
    print(f"Sauvegarde terminée : {len(train_df)} train / {len(test_df)} test.")


if __name__ == "__main__":
    clean_dataset()