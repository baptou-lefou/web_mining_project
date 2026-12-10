"""Partie 1 : Exploration du fichier BRUT.

Le fichier brut est téléchargé depuis Kaggle s'il est absent.

Sorties : data/raw_data/raw_dataset_spotify.csv (si téléchargé)
"""
import shutil # Module qui permet de gérer les fichiers de l'ordi

from outils import config

PART_TITLE = "PARTIE 1 : EXPLORATION DES DONNÉES BRUTES"

def download_raw_data():

    # Si le fichier existe déjà, ne rien faire, juste afficher dans la console
    if config.RAW_PATH.exists():
        print(f"Dataset déjà présent : {config.RAW_PATH.relative_to(config.ROOT)}") #Affiche jusqu'à la racine du projet
        return

    import kagglehub  # Importé seulement si le fichier n'existe pas 

    # Téléchargement du seul fichier dataset.csv dans le cache de kagglehub
    # (renvoie le chemin du CSV dans ce cache)
    csv_path = kagglehub.dataset_download(config.KAGGLE_DATASET, path="dataset.csv")


    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True) # Crée le dossier /data/raw_data/ si il n'extiste pas et /data si il n'existe pas
    shutil.copy(csv_path, config.RAW_PATH) # Copie le fichier CSV dans le dossier /data/raw_data/
    print(f"Dataset sauvegardé dans : {config.RAW_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    print(PART_TITLE)
    download_raw_data()
