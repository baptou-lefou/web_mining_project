# Apport des 10 variables des paroles : interprétation

Écrit à partir des CSV de ce dossier (lancement du 27/12/2026). À relire si le script est relancé.

Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste. Un gain positif veut dire « mieux que la baseline ».

## 1. Les 10 variables améliorent-elles le modèle ?

**Oui, et le gain est stable.**

| Mesure | Baseline (A) | + 10 variables (B) | Gain | Plis améliorés |
|---|---:|---:|---:|---:|
| RMSE en CV | 0,1326 | **0,1250** | 0,0076 (−5,7 %) | 5 / 5 |
| MAE en CV | 0,1051 | **0,0991** | 0,0060 (−5,7 %) | 5 / 5 |
| R² en CV | 0,401 | **0,467** | +0,067 | 5 / 5 |
| RMSE sur le test | 0,1369 | **0,1256** | 0,0113 (−8,3 %) | – |
| MAE sur le test | 0,1085 | **0,1007** | 0,0078 (−7,2 %) | – |
| R² sur le test | 0,365 | **0,465** | +0,101 | – |

- **Stabilité** : le gain de RMSE va de 0,0051 à 0,0106 selon le pli, avec un écart-type de 0,0020. Il est donc toujours nettement positif.
- **Le test confirme la CV** : le gain y est même plus grand, sur des artistes jamais vus.

## 2. Classement des variables

Chaque variable est ajoutée seule à la baseline. Le classement se fait sur le gain moyen de RMSE en CV. La dernière colonne compare ce gain à celui de `is_instrumental` seule (voir la partie 4).

| Rang | Variable | Gain de RMSE | Plis améliorés | Lecture | Écart avec `is_instrumental` (plis où elle fait mieux) |
|---:|---|---:|---:|---|---:|
| 1 | `words_per_minute` | **0,00691** | 5 / 5 | stable | +0,00521 (5 / 5) |
| 2 | `n_words` | **0,00680** | 5 / 5 | stable | +0,00510 (5 / 5) |
| 3 | `repeated_line_ratio` | 0,00243 | 5 / 5 | stable | +0,00074 (4 / 5) |
| 4 | `intro_s` | 0,00230 | 5 / 5 | stable | +0,00061 (3 / 5) |
| 5 | `vocal_coverage` | 0,00203 | 5 / 5 | stable | +0,00034 (3 / 5) |
| 6 | `lexical_diversity` | 0,00199 | 5 / 5 | stable | +0,00030 (2 / 5) |
| 7 | `sentiment_neg` | 0,00188 | 5 / 5 | stable | +0,00018 (4 / 5) |
| 8 | `is_instrumental` | 0,00169 | 5 / 5 | stable | référence |
| 9 | `sentiment_pos` | 0,00161 | 5 / 5 | stable | −0,00008 (1 / 5) |
| 10 | `sentiment_compound` | 0,00137 | 5 / 5 | stable | −0,00032 (1 / 5) |

- **Le volume de paroles domine.** `words_per_minute` apporte à elle seule 91 % du gain des 10 variables. Les 9 autres n'ajoutent ensemble que 0,0007 de plus, et sur 3 plis seulement.
- **`words_per_minute` et `n_words` sont presque à égalité** : 0,0001 d'écart en CV, et 0,0098 de gain chacune sur le test. L'ordre entre les deux ne veut donc rien dire.
- **Les rangs 5 à 9 se tiennent en 0,0004**, moins que la variation d'un pli à l'autre. Il ne faut pas interpréter leur ordre.
- **« Stable » ne veut pas dire « utile par son contenu »** : les 10 variables sont stables, mais la plupart ne font pas nettement mieux que `is_instrumental`.

## 3. Les gains ne s'additionnent pas

La somme des 10 gains individuels est de 0,0290, soit 3,8 fois le gain obtenu ensemble (0,0076). Les variables apportent donc en grande partie la même information. C'est le cas en particulier de l'information « instrumental », que les 10 variables partagent (voir la partie 4).

## 4. Le cas des instrumentaux

Les instrumentaux forment 11,3 % du train (2 377 morceaux sur 21 055). Leurs métriques valent toujours 0 ou NaN. **Chaque variable révèle donc en partie si un morceau est instrumental**, et `is_instrumental` seule donne déjà un gain de 0,0017.

- **Au-delà de cet indicateur** : seules `words_per_minute` et `n_words` font mieux que lui sur les 5 plis, et nettement.
- **Pas d'apport propre démontré** pour les 7 autres : elles font un peu mieux que lui, à peu près aussi bien, ou un peu moins bien, et jamais sur les 5 plis. La plus proche est `repeated_line_ratio`, sur 4 plis. Leur gain ne peut donc pas être attribué au contenu des paroles.
- **Sentiment** : `sentiment_neg` dépasse à peine `is_instrumental` (0,0002), et les deux autres sont en dessous. Rien ne montre ici que le ton des paroles aide à prédire la danceability.
- **`intro_s` et `vocal_coverage`** sont aussi vides pour 11 à 12 % des morceaux chantés, faute de paroles synchronisées. Elles ne dépassent `is_instrumental` que sur 3 plis : ce n'est pas concluant.
- **Les 10 variables ensemble** font mieux que `is_instrumental` seule de 0,0059, sur les 5 plis. L'apport des paroles ne se réduit donc pas à la présence de chant.

## 5. Limites

- **Hyperparamètres réglés pour la baseline.** Ils ne sont pas forcément les meilleurs avec 10 variables de plus : le gain de B pourrait être différent après un nouveau réglage.
- **5 plis seulement.** « Stable » est une règle de lecture, pas un test statistique. Les plis partagent aussi une grande partie de leurs données d'entraînement.
- **Gains non additifs.** Le gain d'une variable seule ne dit pas ce qu'elle apporte en présence des autres.
- **Prédiction, pas causalité.** Une variable utile au modèle n'est pas une cause de la danceability. Le débit de paroles peut refléter le style du morceau mieux que ne le fait le genre Spotify.
- **Jeu commun** : les résultats valent pour des morceaux anglophones ou instrumentaux, d'artistes présents sur Wikipédia.

## 6. Conclusion pour le travail

Nous avons mesuré l'apport de dix variables tirées des paroles à un modèle XGBoost fondé sur la durée, le caractère explicite et le genre, à hyperparamètres et découpage identiques. En validation croisée groupée par artiste, leur ajout réduit la RMSE de 0,1326 à 0,1250, soit 5,7 %, et porte le R² de 0,401 à 0,467. Ce gain apparaît sur les cinq plis et se confirme sur le test, où le R² passe de 0,365 à 0,465. L'essentiel provient du volume de paroles : ajouté seul, le nombre de mots par minute procure 91 % du gain total. Les autres variables améliorent aussi la baseline, mais sept d'entre elles ne font pas nettement mieux qu'un simple indicateur signalant les morceaux instrumentaux. Leur gain ne peut donc pas être attribué au contenu des paroles, en particulier pour le sentiment. Ces résultats traduisent une amélioration prédictive et non un effet causal. Ils restent liés à des hyperparamètres réglés pour la baseline et à cinq plis seulement.
