"""Modèles comparés, chacun avec ses plages d'hyperparamètres.

Utilisé par p8_experiments/baseline.py et par outils/evaluation.py.

Modèles : Dummy (moyenne), Random Forest, XGBoost.

Les modèles reçoivent exactement les mêmes variables : les catégorielles sont
encodées en one-hot (une colonne 0/1 par modalité), les numériques passent
telles quelles.

Les hyperparamètres sont réglés par recherche aléatoire (RandomizedSearchCV dans
p8_experiments/baseline.py) : chaque plage est une distribution dans laquelle on tire
N_ITER combinaisons (voir config.py).
  randint(a, b)    : entier entre a et b - 1
  uniform(a, b)    : réel entre a et a + b
  loguniform(a, b) : réel entre a et b, en échelle log (autant de petites valeurs que de grandes)
  une liste        : une valeur de la liste, tirée au hasard
"""
from scipy.stats import loguniform, randint, uniform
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


# --- Un modèle = une fonction qui renvoie (pipeline, plages d'hyperparamètres) --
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
        "model__n_estimators": randint(100, 301), #Nombre d'arbres de décision construits (100 à 300 : au-delà, gain minime pour beaucoup de calcul)
        "model__max_depth": [10, 20, 30], #Profondeur maximale d'un arbre (pas de None : des arbres sans limite coûtent cher en calcul)
        "model__min_samples_leaf": randint(1, 31), #Nombre d'observations dans une feuille terminale (PEtite valeur, arbre plus complexe, grande limite l'overfitting ) (1 à 30)
        "model__max_features": uniform(0.2, 0.4), #Proportion de variables explicatives considérées (0,2 à 0,6)
    }
    return pipeline, grid


def xgboost(numeric, categorical):
    """XGBoost """
    model = XGBRegressor(tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=1)
    pipeline = Pipeline([("pre", make_preprocessing(numeric, categorical)), ("model", model)])
    grid = {
        "model__n_estimators": randint(100, 801), #Nombre d'arbres de décision construits (100 à 800)
        "model__learning_rate": loguniform(0.01, 0.3), #Taux d'apprentissage (0,01 à 0,3, échelle log)
        "model__max_depth": randint(2, 9), #PRofondeur maximale des arbres (2 à 8)
        "model__min_child_weight": randint(1, 11), #Poids minimal d'une feuille : évite les feuilles construites sur trop peu de morceaux (1 à 10)
        "model__subsample": uniform(0.6, 0.4), #Part des morceaux tirée pour construire chaque arbre, limite l'overfitting (0,6 à 1,0)
    }
    return pipeline, grid
