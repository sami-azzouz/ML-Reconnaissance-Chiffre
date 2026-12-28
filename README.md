# Reconnaissance de chiffres manuscrits : 3 contre 5

Projet de machine learning (module MERR, ENSIIE, 2026), réalisé en binôme par **Mohamed Torkhani** et **Sami Azzouz**.

L'objectif est de distinguer les chiffres manuscrits **3** et **5** à partir d'images de 16 × 16 pixels, puis de régler et de comparer 9 classifieurs vus en cours. Les deux chiffres ont la même boucle en bas : tout se joue dans la moitié haute de l'image.

**Résultat :** les meilleurs modèles atteignent **94,8 % d'exactitude sur le jeu de test** (17 erreurs sur 326 images). La validation croisée retient la **QDA régularisée** (98,9 % en CV, 94,5 % en test).

![Exemples, images moyennes et différence des moyennes](figures/data.png)

## Démarche

- **Données :** 7 291 images d'apprentissage et 2 007 de test. Après sélection des 3 et des 5, il reste 1 214 images d'apprentissage et 326 de test. Chaque image est décrite par 256 pixels entre −1 (blanc) et 1 (noir).
- **Protocole :** tous les hyperparamètres sont choisis par **validation croisée stratifiée à 5 blocs**, sur l'apprentissage seulement. Le jeu de test ne sert qu'une fois, à la fin.
- **Modèles comparés :** Bayes naïf gaussien, LDA, QDA régularisée, régression logistique (L2), KNN, arbre de décision (CART), bagging, forêt aléatoire, Extra-Trees.
- **Indicateurs :** exactitude, précision, rappel, F1 (le 5 est la classe positive), AUC et courbes ROC, analyse des images mal classées.

## Résultats sur le jeu de test

| Modèle | Exactitude CV | Exactitude test | F1 | AUC | Erreurs (sur 326) |
|---|---|---|---|---|---|
| Bayes naïf | 94,7 % | 90,2 % | 89,8 % | 0,962 | 32 |
| LDA | 97,4 % | 92,9 % | 92,9 % | 0,979 | 23 |
| **QDA régularisée** | **98,9 %** | 94,5 % | 94,5 % | 0,989 | 18 |
| Régression logistique | 97,5 % | 91,7 % | 91,6 % | 0,980 | 27 |
| KNN (k = 3) | 98,4 % | **94,8 %** | **94,8 %** | 0,977 | **17** |
| Arbre | 94,6 % | 88,3 % | 88,0 % | 0,909 | 38 |
| Bagging | 96,6 % | 90,2 % | 90,3 % | 0,974 | 32 |
| Forêt aléatoire | 98,4 % | 94,5 % | 94,5 % | 0,987 | 18 |
| Extra-Trees | 98,6 % | **94,8 %** | **94,8 %** | **0,990** | **17** |

![Exactitude par bloc de validation croisée et sur le test](figures/compare.png)

## Ce qu'on retient

- **La grande dimension est la vraie difficulté.** La QDA doit estimer 32 896 termes de covariance par chiffre avec environ 600 images : sans régularisation, la matrice ne s'inverse pas. En la régularisant (λ = 0,1), l'erreur de validation croisée tombe à 1,1 %.
- **Les bons modèles contrôlent tous leur variance**, quelle que soit leur famille : régularisation de la covariance (QDA), pénalisation (régression logistique) ou vote d'arbres peu corrélés (forêt, Extra-Trees).
- **L'erreur d'apprentissage ne dit rien de la généralisation :** le bagging et les forêts classent parfaitement l'apprentissage, mais font entre 17 et 32 erreurs sur le test.
- Plusieurs images de test sont ratées par presque tous les modèles : elles sont très déformées, et une partie de l'erreur vient des données elles-mêmes.

![Courbes ROC](figures/roc.png)

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `MERR_chiffres_3vs5.ipynb` | Le notebook complet : données, réglages, comparaison, figures |
| `rapport/MERR_rapport_3vs5.pdf` | Le rapport final (4 pages) |
| `soutenance/MERR_diapo_finale.pdf` | Les diapositives de la soutenance |
| `figures/` | Les figures produites par le notebook et le tableau `resultats.csv` |
| `zip.train.gz`, `zip.test.gz` | Les données |

## Lancer le notebook

```bash
pip install -r requirements.txt
jupyter notebook MERR_chiffres_3vs5.ipynb
```

Les fichiers `zip.train.gz` et `zip.test.gz` doivent rester dans le même dossier que le notebook. L'exécution complète prend environ 3 minutes. Pour essayer une autre paire de chiffres, modifiez `DIGITS = (3, 5)` dans la première cellule de code.

## Données

Base de chiffres manuscrits *ZIP code* (U.S. Postal Service), distribuée avec le livre *The Elements of Statistical Learning* (Hastie, Tibshirani et Friedman).
