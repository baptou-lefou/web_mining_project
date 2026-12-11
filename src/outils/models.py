"""Modèles comparés, chacun avec sa grille d'hyperparamètres.

Utilisé par p3_experiments.py.

Modèles : Dummy (moyenne), Random Forest, XGBoost.

Les modèles reçoivent exactement les mêmes variables : les catégorielles sont
encodées en one-hot (une colonne 0/1 par modalité), les numériques passent
telles quelles.
"""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from outils import config


def make_preprocessing(numeric, categorical):
    """Même prétraitement pour tous les modèles.
    sparse_output=False : matrice dense. Avec une matrice creuse, XGBoost
    prendrait les zéros non stockés (ex. explicit = 0) pour des valeurs
    manquantes. """ # Ici, pas utile pour la baseline, mais servira aux expériences suivantes
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("num", "passthrough", numeric),
    ])


# --- Un modèle = une fonction qui renvoie (pipeline, grille d'hyperparamètres) --
# Le pipeline met le même prétraitement devant chaque modèle.
def dummy(numeric, categorical):
    """Référence naïve : Prédit toujours la moyenne du train """
    pipeline = Pipeline([("pre", make_preprocessing(numeric, categorical)), ("model", DummyRegressor())])
    return pipeline, {}


def random_forest(numeric, categorical):
    """Random Forest """
    model = RandomForestRegressor(random_state=config.RANDOM_STATE, n_jobs=1) #n_jobs = 1, utilise 1 seul processeur pour les calculs 
    pipeline = Pipeline([("pre", make_preprocessing(numeric, categorical)), ("model", model)])
    grid = {
        "model__n_estimators": [300], #Nombre d'arbres de décision construits
        "model__min_samples_leaf": [5, 20], #Nombre d'observations dans une feuille terminale (PEtite valeur, arbre plus complexe, grande limite l'overfitting )
        "model__max_features": [0.5, 1.0], #Proportion de variables explicatives considérées 
    } #Teste 2 possibilités pour les 2 derniers hyperparamètres
    return pipeline, grid


def xgboost(numeric, categorical):
    """XGBoost """
    model = XGBRegressor(tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=1)
    pipeline = Pipeline([("pre", make_preprocessing(numeric, categorical)), ("model", model)])
    grid = {
        "model__n_estimators": [200, 400], #Nombre d'arbres de décision construits
        "model__learning_rate": [0.05, 0.1], #Taux d'apprentissage 
        "model__max_depth": [3, 6], #PRofondeur maximale des arbres
    }
    return pipeline, grid
