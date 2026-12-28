# Ce que le graphe apporte au modèle : interprétation

Écrit à partir des tableaux de ce dossier (lancement du 28/12/2026). À relire si le script est relancé.

| La question | La réponse |
|---|---|
| 1. Combien de colonnes pour DeepWalk ? | **25** |
| 2. Que vaut le graphe tout seul ? | **Il aide la baseline** : 1,9 % d'erreur en moins avec les cinq mesures, 3,5 % avec DeepWalk |
| 3. Ajoute-t-il quelque chose aux paroles ? | **DeepWalk oui (1,6 % en moins), les cinq mesures non** |
| 4. Quel modèle garder ? | **La baseline + les 10 variables + Doc2Vec (6 colonnes) + DeepWalk (25 colonnes)** : RMSE de 0,1213 en validation croisée et de 0,1200 sur le test |

## Les huit modèles

« Baseline + textes » est le meilleur modèle de `baseline_vs_texts.py` : la baseline, les 10 variables des paroles et Doc2Vec en 6 colonnes. Les plis disent sur combien des 5 plis l'erreur baisse, par rapport au même modèle sans graphe. L'écart-type dit de combien l'erreur change d'un pli à l'autre.

| Graphe ajouté | Colonnes | Baseline : RMSE CV (écart-type) | Plis | RMSE test | R² test | Baseline + textes : RMSE CV (écart-type) | Plis | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sans graphe | – | 0,1326 (0,0022) | – | 0,1369 | 0,365 | 0,1233 (0,0015) | – | 0,1234 | 0,484 |
| 5 mesures | 22 | 0,1301 (0,0028) | 4 sur 5 | 0,1301 | 0,427 | 0,1234 (0,0011) | 2 sur 5 | 0,1224 | 0,493 |
| DeepWalk (25 colonnes) | 25 | 0,1279 (0,0012) | 5 sur 5 | **0,1260** | **0,462** | **0,1213** (0,0014) | 4 sur 5 | **0,1200** | **0,512** |
| 5 mesures + DeepWalk | 47 | **0,1278** (0,0019) | 5 sur 5 | 0,1278 | 0,447 | 0,1216 (0,0014) | 5 sur 5 | 0,1205 | 0,508 |

Les cinq mesures donnent 22 colonnes, car la communauté devient une colonne 0/1 par groupe (18 groupes).

## 1. Combien de colonnes pour DeepWalk ?

On garde la taille qui a la plus petite erreur en validation croisée **avec les textes**, car c'est le modèle final : 25 colonnes (0,1213). Avec la baseline seule, 12 colonnes feraient un peu mieux (0,1276 contre 0,1279).

**La taille exacte compte peu** : de 100 à 12 colonnes, l'erreur reste entre 0,1213 et 0,1220 avec les textes. En dessous, elle remonte, et avec 3 colonnes DeepWalk n'aide plus (0,1236).

## 2. Que vaut le graphe tout seul ?

Les deux façons de lire le graphe améliorent la baseline, et **DeepWalk fait mieux que les cinq mesures** (0,1279 contre 0,1301). Une explication possible : les mesures disent si un artiste est central, alors que DeepWalk dit de quels artistes il est proche. Or des artistes proches font souvent une musique proche.

Le graphe seul reste moins utile que les paroles : la baseline + textes est à 0,1233.

## 3. Ajoute-t-il quelque chose aux paroles ?

- **DeepWalk, oui** : l'erreur passe de 0,1233 à 0,1213, et le test confirme (de 0,1234 à 0,1200). Il apporte donc une information que les paroles n'ont pas.
- **Les cinq mesures, non** : l'erreur ne baisse pas en validation croisée (0,1234). Elle baisse un peu sur le test (0,1224), mais on ne choisit jamais sur le test.
- **Les deux ensemble** ne font pas mieux que DeepWalk seul (0,1216).

## 4. Du point de départ au meilleur modèle

| Modèle | RMSE CV | Écart avec la baseline | RMSE test | Écart avec la baseline |
|---|---:|---:|---:|---:|
| Baseline | 0,1326 | – | 0,1369 | – |
| + textes | 0,1233 | −7,0 % | 0,1234 | −9,9 % |
| + textes + DeepWalk | **0,1213** | **−8,5 %** | **0,1200** | **−12,4 %** |

Sur le test, le modèle explique 51 % de la variance de la danceability, contre 36 % pour la baseline.

## Limites

- **Le gain ajouté aux textes est petit** : 1,6 % en validation croisée, soit 0,0019. C'est à peine plus que l'écart-type entre les plis (0,0014). Il se voit sur 4 plis sur 5 : sur le premier, l'erreur ne change pas.
- **La taille et la note viennent des mêmes 5 plis** : la RMSE de validation croisée du modèle choisi est donc légèrement optimiste. Le test, lui, n'a servi à rien choisir.
- **Les mêmes valeurs pour toutes les chansons d'un artiste** : le graphe ne peut pas expliquer les différences entre deux chansons du même artiste.
- **Les artistes du test sont déjà dans le graphe** : leurs liens servent à construire les mesures et DeepWalk, mais jamais la danceability de leurs chansons. Pour un artiste absent du graphe, il faudrait d'abord chercher ses liens et refaire le calcul.
- **DeepWalk a une part de hasard** (les promenades). La graine est fixée, mais une autre donnerait des chiffres un peu différents.
- **Les hyperparamètres sont ceux de la baseline** : un nouveau réglage pourrait changer l'ordre de modèles très proches.
