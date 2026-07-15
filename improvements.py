"""
Améliorations possibles du TP
"""

import numpy as np
import matplotlib.pyplot as plt

# 1. Visualisation de la frontière de décision
def plot_decision_boundary(X, y, W1, b1, W2, b2, f_act_hid=tanh, f_act_out=sigmoid):
    """
    Visualise la frontière de décision du réseau
    """
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z, _ = forward(grid, W1, b1, W2, b2, f_act_hid, f_act_out)
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, levels=np.linspace(0, 1, 20), cmap='RdBu', alpha=0.8)
    plt.colorbar()
    plt.scatter(X[:, 0], X[:, 1], c=y.flatten(), cmap='RdBu', edgecolors='black')
    plt.title("Frontière de décision du réseau")
    plt.xlabel("x₁")
    plt.ylabel("x₂")
    plt.show()

# 2. Comparaison avec d'autres optimiseurs
def sgd_update(weights, gradients, lr):
    """Stochastic Gradient Descent"""
    return weights - lr * gradients

def momentum_update(weights, gradients, lr, velocity, beta=0.9):
    """SGD avec Momentum"""
    velocity = beta * velocity + (1 - beta) * gradients
    return weights - lr * velocity, velocity

def adam_update(weights, gradients, lr, m, v, t, beta1=0.9, beta2=0.999, eps=1e-8):
    """Adam Optimizer"""
    m = beta1 * m + (1 - beta1) * gradients
    v = beta2 * v + (1 - beta2) * (gradients ** 2)
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    return weights - lr * m_hat / (np.sqrt(v_hat) + eps), m, v

# 3. Analyse de l'importance des features
def feature_importance(X, y, W1):
    """
    Analyse l'importance des features à partir des poids
    """
    importance = np.abs(W1).mean(axis=1)
    plt.bar(['x₁', 'x₂'], importance)
    plt.title("Importance des features")
    plt.ylabel("Importance")
    plt.show()
    return importance

print("📊 Améliorations disponibles:")
print("  1. Visualisation de la frontière de décision")
print("  2. Optimiseurs avancés (Momentum, Adam)")
print("  3. Analyse de l'importance des features")

