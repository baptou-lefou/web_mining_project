# Apport des 12 variables des paroles : interprétation

Écrit à partir des CSV de ce dossier (lancement du 23/12/2026). À relire si le script est relancé.

Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste. Un gain positif veut dire « mieux que la baseline ».

## 1. Les 12 variables améliorent-elles le modèle ?

**Oui, et le gain est stable.**

| Mesure | Baseline (A) | + 12 variables (B) | Gain | Plis améliorés |
|---|---:|---:|---:|---:|
| RMSE en CV | 0,1326 | **0,1248** | 0,0078 (−5,9 %) | 5 / 5 |
| MAE en CV | 0,1053 | **0,0994** | 0,0059 (−5,6 %) | 5 / 5 |
| R² en CV | 0,399 | **0,467** | +0,068 | 5 / 5 |
| RMSE sur le test | 0,1359 | **0,1274** | 0,0085 (−6,3 %) | – |
| MAE sur le test | 0,1079 | **0,1013** | 0,0066 (−6,1 %) | – |
| R² sur le test | 0,377 | **0,453** | +0,076 | – |

- **Stabilité** : le gain de RMSE va de 0,0064 à 0,0092 selon le pli, avec un écart-type de 0,0013. Il est donc toujours nettement positif.
- **Le test confirme la CV** : le gain y est du même ordre, et même un peu plus grand, sur des artistes jamais vus.

## 2. Classement des variables

Chaque variable est ajoutée seule à la baseline. Le classement se fait sur le gain moyen de RMSE en CV. La dernière colonne compare ce gain à celui de `is_instrumental` seule (voir la partie 4).

| Rang | Variable | Gain de RMSE | Plis améliorés | Lecture | Écart avec `is_instrumental` (plis où elle fait mieux) |
|---:|---|---:|---:|---|---:|
| 1 | `words_per_minute` | **0,00684** | 5 / 5 | stable | +0,00448 (5 / 5) |
| 2 | `n_words` | **0,00626** | 5 / 5 | stable | +0,00390 (5 / 5) |
| 3 | `repeated_line_ratio` | 0,00299 | 5 / 5 | stable | +0,00063 (4 / 5) |
| 4 | `lexical_diversity` | 0,00250 | 5 / 5 | stable | +0,00015 (3 / 5) |
| 5 | `top_line_share` | 0,00237 | 5 / 5 | stable | +0,00001 (2 / 5) |
| 6 | `is_instrumental` | 0,00236 | 5 / 5 | stable | référence |
| 7 | `vocal_coverage` | 0,00229 | 5 / 5 | stable | −0,00006 (2 / 5) |
| 8 | `intro_s` | 0,00224 | 5 / 5 | stable | −0,00012 (2 / 5) |
| 9 | `sentiment_neg` | 0,00217 | 5 / 5 | stable | −0,00019 (2 / 5) |
| 10 | `sentiment_pos` | 0,00201 | 5 / 5 | stable | −0,00035 (1 / 5) |
| 11 | `sentiment_compound` | 0,00180 | 5 / 5 | stable | −0,00056 (0 / 5) |
| 12 | `share_vocables` | 0,00137 | 5 / 5 | stable | −0,00098 (0 / 5) |

- **Le volume de paroles domine.** `words_per_minute` apporte à elle seule 88 % du gain des 12 variables. Les 11 autres n'ajoutent ensemble que 0,0009 de plus, mais sur les 5 plis.
- **`words_per_minute` et `n_words` sont proches** : 0,0006 d'écart en CV. Sur le test, elles sont à égalité (0,0073 chacune). L'ordre entre les deux est donc fragile.
- **Les rangs 4 à 9 se tiennent en 0,0003**, moins que la variation d'un pli à l'autre. Il ne faut pas interpréter leur ordre.
- **« Stable » ne veut pas dire « utile par son contenu »** : les 12 variables sont stables, mais la plupart ne font pas mieux que `is_instrumental`.

## 3. Les gains ne s'additionnent pas

La somme des 12 gains individuels est de 0,0352, soit 4,5 fois le gain obtenu ensemble (0,0078). Les variables apportent donc en grande partie la même information. C'est le cas en particulier de l'information « instrumental », que les 12 variables partagent (voir la partie 4).

## 4. Le cas des instrumentaux

Les instrumentaux forment 12,4 % du train (2 354 morceaux sur 18 952). Leurs métriques valent toujours 0 ou NaN. **Chaque variable révèle donc en partie si un morceau est instrumental**, et `is_instrumental` seule donne déjà un gain de 0,0024.

- **Au-delà de cet indicateur** : `words_per_minute` et `n_words` font nettement mieux que lui sur les 5 plis. `repeated_line_ratio` fait un peu mieux, sur 4 plis.
- **Pas d'apport propre démontré** : les 8 autres variables font à peu près aussi bien que lui, ou moins bien. Leur gain ne peut pas être attribué au contenu des paroles.
- **Sentiment** : ses trois variables sont toutes sous `is_instrumental` en CV. Rien ne montre ici que le ton des paroles aide à prédire la danceability.
- **`intro_s` et `vocal_coverage`** sont aussi vides pour 11 à 12 % des morceaux chantés, faute de paroles synchronisées. Sur le test, elles dépassent `is_instrumental` (0,0041 et 0,0040 contre 0,0028), mais pas en CV : ce n'est pas concluant.
- **Les 12 variables ensemble** font mieux que `is_instrumental` seule de 0,0054, sur les 5 plis. L'apport des paroles ne se réduit donc pas à la présence de chant.

## 5. Limites

- **Hyperparamètres réglés pour la baseline.** Ils ne sont pas forcément les meilleurs avec 12 variables de plus : le gain de B pourrait être différent après un nouveau réglage.
- **5 plis seulement.** « Stable » est une règle de lecture, pas un test statistique. Les plis partagent aussi une grande partie de leurs données d'entraînement.
- **Gains non additifs.** Le gain d'une variable seule ne dit pas ce qu'elle apporte en présence des autres.
- **Prédiction, pas causalité.** Une variable utile au modèle n'est pas une cause de la danceability. Le débit de paroles peut refléter le style du morceau mieux que ne le fait le genre Spotify.
- **Jeu commun** : les résultats valent pour des morceaux anglophones ou instrumentaux, d'artistes présents sur Wikipédia.

## 6. Conclusion pour le travail

Nous avons mesuré l'apport de douze variables tirées des paroles à un modèle XGBoost fondé sur la durée, le caractère explicite et le genre, à hyperparamètres et découpage identiques. En validation croisée groupée par artiste, leur ajout réduit la RMSE de 0,1326 à 0,1248, soit 5,9 %, et porte le R² de 0,399 à 0,467. Ce gain apparaît sur les cinq plis et se confirme sur le test, où le R² passe de 0,377 à 0,453. L'essentiel provient du volume de paroles : ajouté seul, le nombre de mots par minute procure 88 % du gain total. Les autres variables améliorent aussi la baseline, mais huit d'entre elles ne font pas nettement mieux qu'un simple indicateur signalant les morceaux instrumentaux. Leur gain ne peut donc pas être attribué au contenu des paroles, en particulier pour le sentiment. Ces résultats traduisent une amélioration prédictive et non un effet causal. Ils restent liés à des hyperparamètres réglés pour la baseline et à cinq plis seulement.
