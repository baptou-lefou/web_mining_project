# Ce que le graphe apporte au modèle : interprétation

Écrit à partir des tableaux de ce dossier (lancement du 29/12/2026, graphe non orienté). À relire si le script est relancé.

| La question | La réponse |
|---|---|
| 1. Combien de colonnes pour DeepWalk ? | **6** |
| 2. Que vaut le graphe tout seul ? | **Les communautés et DeepWalk aident la baseline** (2,6 % et 4,8 % d'erreur en moins), pas les centralités ni le clustering |
| 3. Ajoute-t-il quelque chose aux paroles ? | **DeepWalk oui (2,0 % en moins)**, les communautés très peu (0,4 %) |
| 4. Quel modèle garder ? | **La baseline + les 10 variables + Doc2Vec (6 colonnes) + DeepWalk (6 colonnes)** : RMSE de 0,1208 en validation croisée |

## Les douze modèles

« Baseline + textes » est le meilleur modèle de `baseline_vs_texts.py` : la baseline, les 10 variables des paroles et Doc2Vec en 6 colonnes. Les plis gagnés disent sur combien des 5 plis l'erreur baisse, par rapport au même modèle sans graphe. L'écart-type dit de combien l'erreur change d'un pli à l'autre.

| Graphe ajouté | Variables | Baseline : RMSE CV (écart-type) | Plis gagnés | + textes : RMSE CV (écart-type) | Plis gagnés |
|---|---:|---:|---:|---:|---:|
| sans graphe | – | 0,1326 (0,0022) | – | 0,1233 (0,0015) | – |
| centralités | 3 | 0,1336 (0,0024) | 1 sur 5 | 0,1241 (0,0013) | 0 sur 5 |
| clustering | 1 | 0,1340 (0,0022) | 1 sur 5 | 0,1239 (0,0010) | 1 sur 5 |
| communautés | 1 | 0,1292 (0,0029) | 5 sur 5 | 0,1228 (0,0012) | 4 sur 5 |
| **DeepWalk (6 colonnes)** | **6** | **0,1262 (0,0014)** | **5 sur 5** | **0,1208 (0,0015)** | **5 sur 5** |
| tout le graphe | 11 | 0,1267 (0,0017) | 5 sur 5 | 0,1211 (0,0009) | 5 sur 5 |

Les **centralités** sont `degree`, `closeness` et `betweenness`. La communauté compte pour une seule variable, comme le genre, même si elle devient une colonne 0/1 par groupe (15 groupes).

## 1. Combien de colonnes pour DeepWalk ?

On garde la taille qui a la plus petite erreur en validation croisée : 6 colonnes, avec les textes (0,1208) comme avec la baseline seule (0,1262).

**De 25 à 6 colonnes, l'erreur change très peu** avec les textes (de 0,1211 à 0,1208). Avec 3 colonnes, elle remonte nettement (0,1225).

## 2. Que vaut le graphe tout seul ?

- **Être connu n'aide pas** : avec les centralités, l'erreur monte de 0,1326 à 0,1336. Avec le clustering, elle est à 0,1340.
- **Savoir de qui on est proche aide** : l'erreur baisse à 0,1292 avec les communautés, et à 0,1262 avec DeepWalk, sur les 5 plis. Une explication possible : des artistes proches font souvent une musique proche.

Le graphe seul reste moins utile que les paroles : la baseline + textes est à 0,1233.

## 3. Ajoute-t-il quelque chose aux paroles ?

- **DeepWalk, oui** : l'erreur passe de 0,1233 à 0,1208, et elle baisse sur les 5 plis. Il apporte donc une information que les paroles n'ont pas.
- **Les communautés, un peu** : 0,1228, moins bien que DeepWalk, qui décrit la même chose plus finement.
- **Les centralités et le clustering, non** : l'erreur augmente (0,1241 et 0,1239).
- **Tout le graphe** ne fait pas mieux que DeepWalk seul (0,1211).

## 4. Du point de départ au meilleur modèle

| Modèle | RMSE CV (écart-type) | Écart avec la baseline |
|---|---:|---:|
| Baseline | 0,1326 (0,0022) | – |
| + textes | 0,1233 (0,0015) | −7,0 % |
| + textes + DeepWalk | **0,1208** (0,0015) | **−8,9 %** |

Ce meilleur modèle est le seul, avec la baseline, à être mesuré sur le test (`final_model.py`) : sa RMSE y est de 0,1210, contre 0,1369 pour la baseline, soit 11,6 % de moins. Il explique 50 % de la variance de la danceability, contre 36 % pour la baseline.

## Limites

- **Le gain ajouté aux textes est petit** : 2,0 % en validation croisée, soit 0,0024. C'est plus que l'écart-type entre les plis (0,0015), et il se voit sur les 5 plis.
- **La taille et la note viennent des mêmes 5 plis** : la RMSE de validation croisée du modèle choisi est donc légèrement optimiste. Le test, lui, n'a servi à rien choisir.
- **Les mêmes valeurs pour toutes les chansons d'un artiste** : le graphe ne peut pas expliquer les différences entre deux chansons du même artiste.
- **Les artistes du test sont déjà dans le graphe** : leurs liens servent à construire les mesures et DeepWalk, mais jamais la danceability de leurs chansons. Pour un artiste absent du graphe, il faudrait d'abord chercher ses liens et refaire le calcul.
- **DeepWalk a une part de hasard** (les promenades). La graine est fixée, mais une autre donnerait des chiffres un peu différents.
- **Les hyperparamètres sont ceux de la baseline** : un nouveau réglage pourrait changer l'ordre de modèles très proches.
