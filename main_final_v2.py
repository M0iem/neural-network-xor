#!/usr/bin/env python3
"""
TP - Réseau de Neurones pour XOR - VERSION FINALE (CORRIGÉE)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend non-interactif
import matplotlib.pyplot as plt
import scipy.integrate as integrate
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# FONCTIONS D'ACTIVATION
# ==============================================================================

def sigmoid(x, stable=True):
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x)**2

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

def leaky_relu(x, alpha=0.1):
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivative(x, alpha=0.1):
    return np.where(x > 0, 1, alpha)

def softplus(x):
    return np.log(1 + np.exp(x))

def elu(x, alpha=1.0):
    return np.where(x > 0, x, alpha * (np.exp(x) - 1))

# Dictionnaires
activations = {
    "ReLU": relu,
    "Sigmoid": sigmoid,
    "Tanh": tanh,
    "LeakyReLU": leaky_relu,
    "Softplus": softplus,
    "ELU": elu
}

d_activations = {
    "ReLU": relu_derivative,
    "Sigmoid": sigmoid_derivative,
    "Tanh": tanh_derivative,
    "LeakyReLU": leaky_relu_derivative,
    "Softplus": sigmoid,
    "ELU": lambda x: np.where(x > 0, 1, np.exp(x))
}

colors = {
    "ReLU": "tab:blue",
    "Sigmoid": "tab:orange",
    "Tanh": "tab:green",
    "LeakyReLU": "tab:red",
    "Softplus": "tab:purple",
    "ELU": "tab:brown"
}

# ==============================================================================
# RÉSEAU DE NEURONES
# ==============================================================================

def initialize_parameters(input_dim, hidden_dim, output_dim, seed=42):
    np.random.seed(seed)
    W1 = np.random.randn(input_dim, hidden_dim) * 0.5
    b1 = np.zeros((1, hidden_dim))
    W2 = np.random.randn(hidden_dim, output_dim) * 0.5
    b2 = np.zeros((1, output_dim))
    return W1, b1, W2, b2

def forward(X, W1, b1, W2, b2, f_act_hid, f_act_out):
    Z1 = X @ W1 + b1
    A1 = f_act_hid(Z1)
    Z2 = A1 @ W2 + b2
    y_hat = f_act_out(Z2)
    cache = (X, Z1, A1, Z2, y_hat)
    return y_hat, cache

def mse_loss(y_hat, y):
    return np.mean((y_hat - y) ** 2)

def backward(X, y, y_hat, cache, W2, d_act_hid, d_act_out):
    X, Z1, A1, Z2, _ = cache
    N = y.shape[0]
    
    dY = 2 * (y_hat - y) / N
    dZ2 = dY * d_act_out(Z2)
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * d_act_hid(Z1)
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    
    return dW1, db1, dW2, db2

def train(X, y, W1, b1, W2, b2, lr=0.8, epochs=2000, 
          f_act_hid=tanh, f_act_out=sigmoid,
          d_act_hid=tanh_derivative, d_act_out=sigmoid_derivative,
          verbose=True):
    losses = []
    
    for epoch in range(epochs):
        y_hat, cache = forward(X, W1, b1, W2, b2, f_act_hid, f_act_out)
        loss = mse_loss(y_hat, y)
        losses.append(loss)
        
        dW1, db1, dW2, db2 = backward(X, y, y_hat, cache, W2, d_act_hid, d_act_out)
        
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
        
        if verbose and epoch % 500 == 0:
            print(f"  Epoch {epoch:4d}) Loss = {loss:.6f}")
    
    return W1, b1, W2, b2, losses

def create_xor_dataset():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)
    return X, y

# ==============================================================================
# VISUALISATIONS
# ==============================================================================

def plot_activations():
    """Visualisation des fonctions d'activation"""
    print("\n[1] Visualisation des fonctions d'activation...")
    
    x = np.linspace(-3, 3, 600)
    main_acts = ["ReLU", "Sigmoid", "Tanh", "LeakyReLU"]
    
    # Figure 1: Comparaison
    plt.figure(figsize=(12, 6))
    for act_name in main_acts:
        y = activations[act_name](x)
        plt.plot(x, y, label=act_name, color=colors[act_name], linewidth=2)
    
    plt.title("Comparaison des fonctions d'activation", fontsize=14)
    plt.xlabel("x", fontsize=12)
    plt.ylabel("f(x)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    plt.savefig('activation_comparison.png', dpi=150)
    plt.close()
    print("  ✓ activation_comparison.png")
    
    # Figure 2: Grille 2x2
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    
    for i, act_name in enumerate(main_acts):
        ax = axes_flat[i]
        y = activations[act_name](x)
        ax.plot(x, y, label=act_name, color=colors[act_name], linewidth=2)
        ax.set_title(f"{act_name}", fontsize=12)
        ax.set_xlabel("x", fontsize=10)
        ax.set_ylabel("f(x)", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        ax.legend(loc='best')
    
    plt.suptitle("Fonctions d'activation - Vue individuelle", fontsize=14)
    plt.tight_layout()
    plt.savefig('activation_grid.png', dpi=150)
    plt.close()
    print("  ✓ activation_grid.png")
    
    # Figure 3: 6 fonctions
    plt.figure(figsize=(14, 6))
    all_acts = list(activations.keys())
    for act_name in all_acts:
        y = activations[act_name](x)
        plt.plot(x, y, label=act_name, color=colors.get(act_name, 'gray'), linewidth=2)
    
    plt.title("Comparaison des 6 fonctions d'activation", fontsize=14)
    plt.xlabel("x", fontsize=12)
    plt.ylabel("f(x)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    plt.savefig('6_activations.png', dpi=150)
    plt.close()
    print("  ✓ 6_activations.png")

def confusion_matrix(y_true, y_pred):
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    return TP, TN, FP, FN

def classification_metrics(y_true, y_pred):
    TP, TN, FP, FN = confusion_matrix(y_true, y_pred)
    accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-10)
    precision = TP / (TP + FP + 1e-10)
    recall = TP / (TP + FN + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    return accuracy, precision, recall, f1, (TP, TN, FP, FN)

def make_noisy_xor(n=10, noise=0.08, flip=0.05, seed=42):
    """Génère un dataset XOR bruité - CORRIGÉ"""
    np.random.seed(seed)
    
    # Points de base XOR - FORCER le type float
    points = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=float)
    labels = np.array([0, 1, 1, 0])
    
    # Duplication
    X = np.repeat(points, n, axis=0)
    y = np.repeat(labels, n, axis=0).reshape(-1, 1)
    
    # Ajout de bruit gaussien (maintenant possible car X est float)
    X += np.random.randn(X.shape[0], X.shape[1]) * noise
    
    # Inversion des labels aléatoire
    flip_mask = np.random.rand(X.shape[0]) < flip
    y[flip_mask] = 1 - y[flip_mask]
    
    return X, y

def roc_curve(y_true, y_score):
    thresholds = np.linspace(1, 0, 200)
    tpr_list = []
    fpr_list = []
    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        TP, TN, FP, FN = confusion_matrix(y_true, y_pred)
        tpr = TP / (TP + FN + 1e-10)
        fpr = FP / (FP + TN + 1e-10)
        tpr_list.append(tpr)
        fpr_list.append(fpr)
    return np.array(tpr_list), np.array(fpr_list)

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("=" * 60)
    print("TP - RÉSEAU DE NEURONES POUR XOR")
    print("=" * 60)
    
    # 1. Visualisation des fonctions d'activation
    plot_activations()
    
    # 2. XOR
    print("\n[2] Résolution du problème XOR...")
    X, y = create_xor_dataset()
    W1, b1, W2, b2 = initialize_parameters(2, 3, 1)
    
    print("  Entraînement en cours...")
    W1t, b1t, W2t, b2t, losses = train(
        X, y, W1, b1, W2, b2,
        lr=0.8, epochs=4000,
        f_act_hid=tanh, f_act_out=sigmoid,
        d_act_hid=tanh_derivative, d_act_out=sigmoid_derivative
    )
    
    # Courbe de loss
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title("Convergence de la loss sur XOR", fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss (MSE)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('xor_loss.png', dpi=150)
    plt.close()
    print("  ✓ xor_loss.png")
    
    # Prédictions
    y_pred, _ = forward(X, W1t, b1t, W2t, b2t, tanh, sigmoid)
    y_classes = (y_pred >= 0.5).astype(int)
    accuracy = np.mean(y_classes == y)
    
    print("\n  Résultats XOR:")
    print("  " + "-" * 50)
    print("  Input    | Target | Prédiction | Classe")
    print("  " + "-" * 50)
    for i in range(len(X)):
        print(f"  [{X[i,0]:.0f}, {X[i,1]:.0f}] | {int(y[i,0]):6d} | {y_pred[i,0]:10.4f} | {int(y_classes[i,0]):6d}")
    
    print(f"\n  ✅ Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # 3. Dataset bruité
    print("\n[3] Évaluation sur dataset bruité...")
    X_noisy, y_noisy = make_noisy_xor(n=80, noise=0.08, flip=0.05, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X_noisy, y_noisy, test_size=0.2, random_state=42
    )
    print(f"  Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    
    W1n, b1n, W2n, b2n = initialize_parameters(2, 3, 1, seed=43)
    print("  Entraînement en cours (10 000 epochs)...")
    W1nt, b1nt, W2nt, b2nt, losses_noisy = train(
        X_train, y_train, W1n, b1n, W2n, b2n,
        lr=0.5, epochs=10000,
        f_act_hid=tanh, f_act_out=sigmoid,
        d_act_hid=tanh_derivative, d_act_out=sigmoid_derivative,
        verbose=True
    )
    
    # Courbe de loss bruitée
    plt.figure(figsize=(10, 6))
    plt.plot(losses_noisy)
    plt.title("Convergence de la loss sur dataset bruité", fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss (MSE)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('noisy_loss.png', dpi=150)
    plt.close()
    print("  ✓ noisy_loss.png")
    
    # Évaluation
    y_pred_test, _ = forward(X_test, W1nt, b1nt, W2nt, b2nt, tanh, sigmoid)
    y_pred_class = (y_pred_test >= 0.5).astype(int)
    y_true = y_test.flatten()
    y_score = y_pred_test.flatten()
    
    accuracy, precision, recall, f1, (TP, TN, FP, FN) = classification_metrics(y_true, y_pred_class)
    
    print("\n  Métriques de classification:")
    print("  " + "-" * 40)
    print(f"  ✅ Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  ✅ Precision: {precision:.4f}")
    print(f"  ✅ Recall   : {recall:.4f}")
    print(f"  ✅ F1-Score : {f1:.4f}")
    print(f"  TP={TP}, TN={TN}, FP={FP}, FN={FN}")
    
    # Matrice de confusion
    cm = np.array([[TN, FP], [FN, TP]])
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Matrice de Confusion', fontsize=14)
    plt.colorbar()
    plt.xticks([0, 1], ['Classe 0', 'Classe 1'])
    plt.yticks([0, 1], ['Classe 0', 'Classe 1'])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", 
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=16)
    plt.ylabel('Vérité terrain')
    plt.xlabel('Prédiction')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.close()
    print("  ✓ confusion_matrix.png")
    
    # ROC
    TPR, FPR = roc_curve(y_test, y_score)
    plt.figure(figsize=(10, 8))
    plt.plot(FPR, TPR, 'b-', linewidth=2, label='ROC Curve')
    plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Courbe ROC', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower right')
    auc = integrate.trapezoid(TPR, FPR)
    plt.text(0.6, 0.2, f'AUC = {auc:.4f}', fontsize=14, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white"))
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=150)
    plt.close()
    print(f"  ✓ roc_curve.png (AUC = {auc:.4f})")
    
    print("\n" + "=" * 60)
    print("✅ TP TERMINÉ AVEC SUCCÈS!")
    print("=" * 60)
    print("\n📊 Fichiers générés:")
    print("  ✅ activation_comparison.png")
    print("  ✅ activation_grid.png")
    print("  ✅ 6_activations.png")
    print("  ✅ xor_loss.png")
    print("  ✅ noisy_loss.png")
    print("  ✅ confusion_matrix.png")
    print("  ✅ roc_curve.png")

if __name__ == "__main__":
    main()
