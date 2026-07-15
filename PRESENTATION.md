# Présentation TP - Réseau de Neurones pour XOR

## Slide 1: Introduction
- Objectif: Implémenter un réseau de neurones from scratch
- Problème: XOR (OU exclusif)
- Technologie: NumPy, Matplotlib

## Slide 2: Architecture
- 2 entrées → 3 neurones cachés → 1 sortie
- Activation: Tanh (cachée), Sigmoid (sortie)

## Slide 3: Fonctions d'activation
- 6 fonctions implémentées
- Visualisation comparative

## Slide 4: Forward Propagation
- Z₁ = X·W₁ + b₁
- A₁ = tanh(Z₁)
- Z₂ = A₁·W₂ + b₂
- ŷ = sigmoid(Z₂)

## Slide 5: Backpropagation
- Calcul des gradients
- Mise à jour des poids

## Slide 6: Résultats XOR
- Accuracy: 100%
- Loss: 0.0003

## Slide 7: Résultats bruités
- Accuracy: ~94%
- AUC: ~0.89

## Slide 8: Conclusion
- ✅ Objectifs atteints
- ✅ Compréhension approfondie
- ✅ Compétences acquises
