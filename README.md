# 🧠 Réseau de Neurones pour XOR

## Implémentation from scratch avec NumPy

### 📝 Description

Ce projet implémente un réseau de neurones multicouche **2 → 3 → 1** en utilisant principalement **NumPy** et **Matplotlib** afin de résoudre le problème logique XOR.

Le projet couvre les principales étapes de création et d'entraînement d'un réseau de neurones : fonctions d'activation, propagation avant, rétropropagation, entraînement et évaluation des performances.

## 🎯 Objectifs

* Implémenter plusieurs fonctions d'activation : Sigmoid, Tanh, ReLU, Leaky ReLU, Softplus et ELU
* Visualiser et comparer les fonctions d'activation
* Implémenter un réseau de neurones de type Entrée → Couche cachée → Sortie
* Réaliser la propagation avant (Forward Propagation)
* Implémenter l'algorithme de rétropropagation (Backpropagation)
* Entraîner le réseau sur le problème XOR
* Tester le modèle sur des données XOR bruitées
* Évaluer les performances avec différentes métriques

## 📊 Architecture du réseau

```
Entrée (2) → Couche Cachée (3) → Sortie (1)
```

Le réseau est composé de :

* 2 neurones dans la couche d'entrée
* 3 neurones dans la couche cachée
* 1 neurone dans la couche de sortie

## 📈 Résultats

| Dataset    | Accuracy | Precision | Recall | F1-Score | AUC   |
| ---------- | -------- | --------- | ------ | -------- | ----- |
| XOR pur    | 100%     | -         | -      | -        | -     |
| XOR bruité | ~94%     | ~91%      | ~94%   | ~93%     | ~0.89 |

## 🖼️ Visualisations

Le projet génère plusieurs visualisations permettant d'analyser le comportement et les performances du réseau :

1. Comparaison des fonctions d'activation
2. Grille 2×2 des fonctions d'activation
3. Comparaison de 6 fonctions d'activation
4. Courbe de convergence du XOR
5. Courbe de convergence sur les données bruitées
6. Matrice de confusion
7. Courbe ROC

## 🚀 Installation

### Cloner le dépôt

```bash
git clone https://github.com/votre-username/neural-network-xor.git
cd neural-network-xor
```

### Créer un environnement virtuel

```bash
python3 -m venv venv
```

### Activer l'environnement virtuel

Sur Linux ou macOS :

```bash
source venv/bin/activate
```

Sur Windows :

```bash
venv\Scripts\activate
```

### Installer les dépendances

```bash
pip install numpy matplotlib scipy scikit-learn
```

Ou, si un fichier `requirements.txt` est disponible :

```bash
pip install -r requirements.txt
```

## 💻 Exécution

Pour lancer le programme principal :

```bash
python main_final_v2.py
```

## 📁 Structure du projet

```text
neural-network-xor/
├── main_final_v2.py          # Code principal
├── check_tp.py               # Script de vérification
├── README.md                 # Documentation du projet
├── .gitignore                # Fichiers ignorés par Git
├── RAPPORT_TP.md             # Rapport complet
├── PRESENTATION.md           # Présentation
├── activation_comparison.png # Comparaison des activations
├── activation_grid.png       # Grille des activations
├── 6_activations.png         # Six fonctions d'activation
├── xor_loss.png              # Courbe de convergence XOR
├── noisy_loss.png            # Courbe de convergence bruitée
├── confusion_matrix.png      # Matrice de confusion
└── roc_curve.png             # Courbe ROC
```

## 🛠️ Technologies utilisées

* **Python** — Langage de programmation
* **NumPy** — Calculs matriciels et numériques
* **Matplotlib** — Visualisation des résultats
* **SciPy** — Calculs scientifiques
* **Scikit-learn** — Préparation et évaluation des données

## 📚 Fonctions d'activation

| Fonction   | Formule                     |
| ---------- | --------------------------- |
| Sigmoid    | σ(x) = 1 / (1 + e⁻ˣ)        |
| Tanh       | tanh(x)                     |
| ReLU       | max(0, x)                   |
| Leaky ReLU | max(αx, x)                  |
| Softplus   | ln(1 + eˣ)                  |
| ELU        | x si x > 0, α(eˣ − 1) sinon |

## 🧪 Évaluation du modèle

Les performances du réseau sont évaluées à l'aide de plusieurs métriques :

* Accuracy
* Precision
* Recall
* F1-Score
* Matrice de confusion
* Courbe ROC
* AUC

Ces métriques permettent d'analyser la capacité du réseau à apprendre le problème XOR et à généraliser sur des données bruitées.

## 📦 Dépendances

Le fichier `requirements.txt` peut contenir :

```text
numpy>=1.21.0
matplotlib>=3.4.0
scipy>=1.7.0
scikit-learn>=0.24.0
```

## 👩‍💻 Auteur

**Meriem Yafir**

## 📅 Date

**Juillet 2026**

