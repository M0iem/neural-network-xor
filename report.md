# Rapport TP - Implémentation d’un Mini Réseau de Neurones avec NumPy

## Introduction

L’objectif de ce TP est d’implémenter un réseau de neurones artificiels à partir de zéro en utilisant principalement la bibliothèque NumPy. Le travail consiste à étudier différentes fonctions d’activation, construire un réseau de neurones multicouche capable de résoudre le problème XOR, évaluer ses performances sur des données bruitées et analyser l’influence de plusieurs hyperparamètres.

## 1. Fonctions d’activation

Plusieurs fonctions d’activation ont été implémentées et visualisées :

* Sigmoid : utilisée principalement pour la classification binaire.
* Tanh : produit des valeurs comprises entre -1 et 1 et facilite la convergence.
* ReLU : retourne 0 pour les valeurs négatives et conserve les valeurs positives.
* Leaky ReLU : variante de ReLU permettant de conserver un faible gradient pour les valeurs négatives.
* Softplus : approximation continue de la fonction ReLU.
* ELU : améliore la propagation du gradient pour les valeurs négatives.

Les différentes représentations graphiques permettent de comparer le comportement de ces fonctions sur l’intervalle [-3, 3].

## 2. Architecture du réseau de neurones

Le réseau utilisé pour résoudre le problème XOR possède l’architecture suivante :

Entrée (2 neurones) → Couche cachée (3 neurones) → Sortie (1 neurone)

Les paramètres du réseau sont :

* W1 : matrice de poids de dimension (2, 3)
* b1 : biais de la couche cachée de dimension (1, 3)
* W2 : matrice de poids de dimension (3, 1)
* b2 : biais de sortie de dimension (1, 1)

La fonction Tanh est utilisée dans la couche cachée et la fonction Sigmoid dans la couche de sortie.

### Propagation avant

La propagation avant est réalisée selon les équations suivantes :

Z1 = X × W1 + b1

A1 = tanh(Z1)

Z2 = A1 × W2 + b2

ŷ = sigmoid(Z2)

La fonction de coût utilisée est l’erreur quadratique moyenne (MSE).

### Rétropropagation

La rétropropagation permet de calculer les gradients des poids et des biais grâce à la règle de la chaîne. Les paramètres sont ensuite mis à jour par descente de gradient afin de réduire progressivement la fonction de coût.

## 3. Résolution du problème XOR

Le dataset XOR contient les quatre combinaisons suivantes :

| Entrée | Sortie attendue |
| ------ | --------------- |
| (0,0)  | 0               |
| (0,1)  | 1               |
| (1,0)  | 1               |
| (1,1)  | 0               |

Le réseau est entraîné pendant 4000 époques avec un taux d’apprentissage de 0,8.

Après l’entraînement, la fonction de coût diminue progressivement et le réseau réussit à apprendre la relation non linéaire du problème XOR.

La précision obtenue est de 100 %, ce qui montre que l’architecture 2→3→1 est suffisante pour résoudre correctement ce problème.

## 4. Évaluation sur un dataset bruité

Afin d’évaluer la robustesse du modèle, un dataset XOR bruité est généré. Un bruit gaussien est ajouté aux données et environ 5 % des labels sont inversés.

Le dataset est ensuite divisé en deux parties :

* 80 % pour l’entraînement
* 20 % pour le test

Le modèle est évalué à l’aide des métriques suivantes :

* Accuracy
* Precision
* Recall
* F1-Score
* Matrice de confusion
* Courbe ROC et AUC

Les résultats montrent que le réseau conserve de bonnes performances malgré la présence de bruit. La matrice de confusion permet d’analyser les bonnes et mauvaises classifications, tandis que la courbe ROC mesure la capacité du modèle à distinguer les deux classes.

## 5. Étude des hyperparamètres

Une étude expérimentale a été réalisée afin d’analyser l’influence de plusieurs hyperparamètres.

### 5.1 Taux d’apprentissage

Plusieurs valeurs ont été testées : 0.01, 0.05, 0.1, 0.5, 1.0 et 2.0.

Un taux d’apprentissage trop faible entraîne une convergence lente. À l’inverse, une valeur trop élevée peut rendre l’apprentissage instable. Les valeurs intermédiaires offrent généralement une meilleure convergence.

### 5.2 Nombre de neurones cachés

Les tailles suivantes ont été testées : 1, 2, 3, 5, 10 et 20 neurones.

Le problème XOR peut être résolu avec un petit nombre de neurones cachés. Une architecture de 3 neurones cachés offre un bon compromis entre simplicité et performance.

### 5.3 Fonctions d’activation

Les fonctions Sigmoid, Tanh, ReLU et Leaky ReLU ont été comparées.

Les résultats montrent que le choix de la fonction d’activation influence directement la vitesse de convergence et la valeur finale de la fonction de coût. La fonction Tanh est particulièrement adaptée à cette architecture pour résoudre le problème XOR.

## Conclusion

Ce TP a permis de comprendre les principales étapes de fonctionnement d’un réseau de neurones : initialisation des paramètres, propagation avant, calcul de la fonction de coût, rétropropagation et mise à jour des poids.

Le réseau 2→3→1 implémenté avec NumPy réussit à résoudre le problème XOR avec une excellente précision. Les tests sur les données bruitées montrent également une bonne robustesse du modèle. Enfin, l’étude des hyperparamètres met en évidence l’importance du taux d’apprentissage, du nombre de neurones cachés et du choix des fonctions d’activation sur les performances du réseau.

## Fichiers générés

* activation_comparison.png
* activation_grid.png
* 6_activations.png
* xor_loss.png
* noisy_loss.png
* confusion_matrix.png
* roc_curve.png
* hyperparameters_study.png

