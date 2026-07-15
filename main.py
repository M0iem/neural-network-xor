#!/usr/bin/env python3
"""
TP - Implémentation d'un Mini Réseau de Neurones avec NumPy
Exécution complète depuis le terminal
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integrate
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# PARTIE 1: FONCTIONS D'ACTIVATION
# ==============================================================================

def sigmoid(x, stable=True):
    """Fonction sigmoid avec version stable"""
    if stable:
        return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """Dérivée sigmoid"""
    s = sigmoid(x)
    return s * (1 - s)

def tanh(x):
    """Tangente hyperbolique"""
    return np.tanh(x)

def tanh_derivative(x):
    """Dérivée tanh"""
    return 1 - np.tanh(x)**2

def relu(x):
    """ReLU"""
    return np.maximum(0, x)

def relu_derivative(x):
    """Dérivée ReLU"""
    return np.where(x > 0, 1, 0)

def leaky_relu(x, alpha=0.1):
    """Leaky ReLU"""
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivative(x, alpha=0.1):
    """Dérivée Leaky ReLU"""
    return np.where(x > 0, 1, alpha)

def softplus(x):
    """Softplus"""
    return np.log(1 + np.exp(x))

def elu(x, alpha=1.0):
    """ELU"""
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

markers = {
    "ReLU": "o",
    "Sigmoid": "s",
    "Tanh": "^",
    "LeakyReLU": "D",
    "Softplus": "x",
    "ELU": "*"
}

# ==============================================================================
# PARTIE 2: VISUALISATION DES FONCTIONS D'ACTIVATION
# ==============================================================================

def plot_activations():
    """Visualisation des fonctions d'activation"""
    print("\n[1] Visualisation des fonctions d'activation...")
    
    x = np.linspace(-3, 3, 600)
    
    # Figure 1: Comparaison sur une figure
    plt.figure(figsize=(12, 6))
    
    # 4 fonctions principales
    main_acts = ["ReLU", "Sigmoid", "Tanh", "LeakyReLU"]
    for act_name in main_acts:
        y = activations[act_name](x)
        plt.plot(x, y, label=act_name, color=colors[act_name], 
                linewidth=2, marker=markers[act_name], markevery=50, markersize=6)
    
    plt.title("Comparaison des fonctions d'activation", fontsize=14)
    plt.xlabel("x", fontsize=12)
    plt.ylabel("f(x)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    plt.savefig('activation_comparison.png', dpi=150)
    plt.show()
    
    # Figure 2: Grille 2x2
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    
    for i, act_name in enumerate(main_acts):
        ax = axes_flat[i]
        y = activations[act_name](x)
        ax.plot(x, y, label=act_name, color=colors[act_name], linewidth=2,
               marker=markers[act_name], markevery=50, markersize=5)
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
    plt.show()
    
    # Figure 3: Toutes les 6 fonctions
    plt.figure(figsize=(14, 6))
    all_acts = list(activations.keys())
    for act_name in all_acts:
        y = activations[act_name](x)
        plt.plot(x, y, label=act_name, color=colors.get(act_name, 'gray'),
                linewidth=2, marker=markers.get(act_name, '.'), markevery=50, markersize=5)
    
    plt.title("Comparaison des 6 fonctions d'activation", fontsize=14)
    plt.xlabel("x", fontsize=12)
    plt.ylabel("f(x)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    plt.savefig('6_activations.png', dpi=150)
    plt.show()
    
    print("  ✓ Visualisations sauvegardées")

# ==============================================================================
# PARTIE 3: RÉSEAU DE NEURONES POUR XOR
# ==============================================================================

def initialize_parameters(input_dim, hidden_dim, output_dim, seed=42):
    """Initialisation des poids et biais"""
    np.random.seed(seed)
    W1 = np.random.randn(input_dim, hidden_dim) * 0.5
    b1 = np.zeros((1, hidden_dim))
    W2 = np.random.randn(hidden_dim, output_dim) * 0.5
    b2 = np.zeros((1, output_dim))
    return W1, b1, W2, b2

def forward(X, W1, b1, W2, b2, f_act_hid, f_act_out):
    """Propagation avant"""
    Z1 = X @ W1 + b1
    A1 = f_act_hid(Z1)
    Z2 = A1 @ W2 + b2
    y_hat = f_act_out(Z2)
    cache = (X, Z1, A1, Z2, y_hat)
    return y_hat, cache

def mse_loss(y_hat, y):
    """Mean Squared Error"""
    return np.mean((y_hat - y) ** 2)

def backward(X, y, y_hat, cache, d_act_hid, d_act_out):
    """Rétropropagation"""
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
    """Entraînement du réseau"""
    losses = []
    
    for epoch in range(epochs):
        y_hat, cache = forward(X, W1, b1, W2, b2, f_act_hid, f_act_out)
        loss = mse_loss(y_hat, y)
        losses.append(loss)
        
        dW1, db1, dW2, db2 = backward(X, y, y_hat, cache, d_act_hid, d_act_out)
        
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
        
        if verbose and epoch % 500 == 0:
            print(f"  Epoch {epoch:4d}) Loss = {loss:.6f}")
    
    return W1, b1, W2, b2, losses

def create_xor_dataset():
    """Création du dataset XOR"""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)
    return X, y

def train_xor():
    """Entraînement sur XOR"""
    print("\n[2] Résolution du problème XOR...")
    
    X, y = create_xor_dataset()
    print(f"  Dataset XOR: {X.shape[0]} exemples")
    
    W1, b1, W2, b2 = initialize_parameters(2, 3, 1)
    print(f"  W1: {W1.shape}, b1: {b1.shape}, W2: {W2.shape}, b2: {b2.shape}")
    
    print("\n  Entraînement en cours...")
    W1t, b1t, W2t, b2t, losses = train(
        X, y, W1, b1, W2, b2,
        lr=0.8, epochs=4000,
        f_act_hid=tanh, f_act_out=sigmoid,
        d_act_hid=tanh_derivative, d_act_out=sigmoid_derivative
    )
    
    # Visualisation de la loss
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title("Convergence de la loss sur XOR", fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss (MSE)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('xor_loss.png', dpi=150)
    plt.show()
    
    # Prédictions
    y_pred, _ = forward(X, W1t, b1t, W2t, b2t, tanh, sigmoid)
    y_classes = (y_pred >= 0.5).astype(int)
    
    print("\n  Résultats:")
    print("  " + "-" * 40)
    print("  Input  | Target | Prédiction | Classe")
    print("  " + "-" * 40)
    for i in range(len(X)):
        print(f"  {X[i]} | {y[i][0]:6d} | {y_pred[i][0]:10.4f} | {y_classes[i][0]:6d}")
    
    accuracy = np.mean(y_classes == y)
    print(f"\n  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    return W1t, b1t, W2t, b2t, losses

# ==============================================================================
# PARTIE 4: DATASET BRUITÉ ET ÉVALUATION
# ==============================================================================

def make_noisy_xor(n=10, noise=0.08, flip=0.05, seed=42):
    """Génère un dataset XOR bruité"""
    np.random.seed(seed)
    
    points = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    labels = np.array([0, 1, 1, 0])
    
    X = np.repeat(points, n, axis=0)
    y = np.repeat(labels, n, axis=0).reshape(-1, 1)
    
    X += np.random.randn(X.shape[0], X.shape[1]) * noise
    flip_mask = np.random.rand(X.shape[0]) < flip
    y[flip_mask] = 1 - y[flip_mask]
    
    return X, y

def confusion_matrix(y_true, y_pred):
    """Calcule la matrice de confusion"""
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    return TP, TN, FP, FN

def classification_metrics(y_true, y_pred):
    """Calcule les métriques"""
    TP, TN, FP, FN = confusion_matrix(y_true, y_pred)
    
    accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-10)
    precision = TP / (TP + FP + 1e-10)
    recall = TP / (TP + FN + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    
    return accuracy, precision, recall, f1, (TP, TN, FP, FN)

def plot_confusion_matrix(TP, TN, FP, FN):
    """Visualise la matrice de confusion"""
    cm = np.array([[TN, FP], [FN, TP]])
    
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Matrice de Confusion', fontsize=14)
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Classe 0', 'Classe 1'], fontsize=12)
    plt.yticks(tick_marks, ['Classe 0', 'Classe 1'], fontsize=12)
    
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", 
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=16)
    
    plt.ylabel('Vérité terrain', fontsize=12)
    plt.xlabel('Prédiction', fontsize=12)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()

def roc_curve(y_true, y_score):
    """Calcule la courbe ROC"""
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
    
    return np.array(tpr_list), np.array(fpr_list), thresholds

def plot_roc_curve(y_test, y_score):
    """Trace la courbe ROC"""
    TPR, FPR, _ = roc_curve(y_test, y_score)
    
    plt.figure(figsize=(10, 8))
    plt.plot(FPR, TPR, 'b-', linewidth=2, label='ROC Curve')
    plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Random (AUC = 0.5)')
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.title('Courbe ROC', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower right', fontsize=12)
    
    auc = integrate.trapezoid(TPR, FPR)
    plt.text(0.6, 0.2, f'AUC = {auc:.4f}', fontsize=14, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"))
    
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=150)
    plt.show()
    return auc

def train_noisy_xor():
    """Entraînement sur dataset bruité"""
    print("\n[3] Évaluation sur dataset bruité...")
    
    # Génération du dataset
    X, y = make_noisy_xor(n=80, noise=0.08, flip=0.05, seed=42)
    print(f"  Dataset: {X.shape[0]} exemples, {X.shape[1]} features")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    
    # Initialisation
    W1, b1, W2, b2 = initialize_parameters(2, 3, 1, seed=43)
    
    # Entraînement
    print("\n  Entraînement en cours...")
    W1t, b1t, W2t, b2t, losses = train(
        X_train, y_train, W1, b1, W2, b2,
        lr=0.5, epochs=10000,
        f_act_hid=tanh, f_act_out=sigmoid,
        d_act_hid=tanh_derivative, d_act_out=sigmoid_derivative,
        verbose=True
    )
    
    # Visualisation de la loss
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title("Convergence de la loss sur dataset bruité", fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss (MSE)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('noisy_loss.png', dpi=150)
    plt.show()
    
    # Prédictions
    y_pred, _ = forward(X_test, W1t, b1t, W2t, b2t, tanh, sigmoid)
    y_pred_class = (y_pred >= 0.5).astype(int)
    y_score = y_pred.flatten()
    y_true = y_test.flatten()
    
    # Métriques
    accuracy, precision, recall, f1, (TP, TN, FP, FN) = classification_metrics(y_true, y_pred_class)
    
    print("\n  Métriques de classification:")
    print("  " + "-" * 40)
    print(f"  Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall   : {recall:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"  TP={TP}, TN={TN}, FP={FP}, FN={FN}")
    
    # Visualisations
    plot_confusion_matrix(TP, TN, FP, FN)
    auc = plot_roc_curve(y_test, y_score)
    print(f"  AUC = {auc:.4f}")
    
    return W1t, b1t, W2t, b2t, losses

# ==============================================================================
# PARTIE 5: ÉTUDE DES HYPERPARAMÈTRES
# ==============================================================================

def study_hyperparameters():
    """Étude de l'influence des hyperparamètres"""
    print("\n[4] Étude des hyperparamètres...")
    
    X, y = create_xor_dataset()
    
    # 1. Taux d'apprentissage
    print("\n  1. Influence du taux d'apprentissage:")
    learning_rates = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
    lr_results = []
    
    for lr in learning_rates:
        W1, b1, W2, b2 = initialize_parameters(2, 3, 1, seed=42)
        _, _, _, _, losses = train(
            X, y, W1, b1, W2, b2,
            lr=lr, epochs=2000,
            f_act_hid=tanh, f_act_out=sigmoid,
            d_act_hid=tanh_derivative, d_act_out=sigmoid_derivative,
            verbose=False
        )
        final_loss = losses[-1]
        lr_results.append((lr, final_loss))
        print(f"    LR={lr:4.2f}: Loss={final_loss:.6f}")
    
    # 2. Nombre de neurones cachés
    print("\n  2. Influence du nombre de neurones cachés:")
    hidden_sizes = [1, 2, 3, 5, 10, 20]
    hidden_results = []
    
    for h_size in hidden_sizes:
        W1, b1, W2, b2 = initialize_parameters(2, h_size, 1, seed=42)
        _, _, _, _, losses = train(
            X, y, W1, b1, W2, b2,
            lr=0.5, epochs=2000,
            f_act_hid=tanh, f_act_out=sigmoid,
            d_act_hid=tanh_derivative, d_act_out=sigmoid_derivative,
            verbose=False
        )
        final_loss = losses[-1]
        hidden_results.append((h_size, final_loss))
        print(f"    Hidden={h_size:2d}: Loss={final_loss:.6f}")
    
    # 3. Fonctions d'activation
    print("\n  3. Influence de la fonction d'activation:")
    activation_functions = {
        'Sigmoid': (sigmoid, sigmoid_derivative),
        'Tanh': (tanh, tanh_derivative),
        'ReLU': (relu, relu_derivative),
        'LeakyReLU': (leaky_relu, leaky_relu_derivative)
    }
    
    act_results = []
    for act_name, (f_act, d_act) in activation_functions.items():
        W1, b1, W2, b2 = initialize_parameters(2, 3, 1, seed=42)
        _, _, _, _, losses = train(
            X, y, W1, b1, W2, b2,
            lr=0.5, epochs=2000,
            f_act_hid=f_act, f_act_out=sigmoid,
            d_act_hid=d_act, d_act_out=sigmoid_derivative,
            verbose=False
        )
        final_loss = losses[-1]
        act_results.append((act_name, final_loss))
        print(f"    {act_name:10s}: Loss={final_loss:.6f}")
    
    # Visualisation des résultats
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Taux d'apprentissage
    ax1 = axes[0]
    lrs, losses_lr = zip(*lr_results)
    ax1.bar(range(len(lrs)), losses_lr, color='skyblue')
    ax1.set_xticks(range(len(lrs)))
    ax1.set_xticklabels([f"{l:.2f}" for l in lrs])
    ax1.set_xlabel("Learning Rate", fontsize=11)
    ax1.set_ylabel("Loss finale", fontsize=11)
    ax1.set_title("Influence du Learning Rate", fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Neurones cachés
    ax2 = axes[1]
    hs, losses_h = zip(*hidden_results)
    ax2.bar(range(len(hs)), losses_h, color='lightgreen')
    ax2.set_xticks(range(len(hs)))
    ax2.set_xticklabels([str(h) for h in hs])
    ax2.set_xlabel("Nombre de neurones cachés", fontsize=11)
    ax2.set_ylabel("Loss finale", fontsize=11)
    ax2.set_title("Influence des neurones cachés", fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # Fonctions d'activation
    ax3 = axes[2]
    acts, losses_act = zip(*act_results)
    ax3.bar(range(len(acts)), losses_act, color='lightcoral')
    ax3.set_xticks(range(len(acts)))
    ax3.set_xticklabels(acts, rotation=15, ha='right')
    ax3.set_xlabel("Fonction d'activation", fontsize=11)
    ax3.set_ylabel("Loss finale", fontsize=11)
    ax3.set_title("Influence de l'activation", fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('hyperparameters_study.png', dpi=150)
    plt.show()
    
    print("\n  ✓ Étude des hyperparamètres terminée")

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    """Fonction principale"""
    print("=" * 60)
    print("TP - RÉSEAU DE NEURONES POUR XOR")
    print("=" * 60)
    print("\nCe programme implémente un réseau de neurones 2→3→1")
    print("pour résoudre le problème XOR.")
    
    # Exécution de toutes les parties
    plot_activations()
    train_xor()
    train_noisy_xor()
    study_hyperparameters()
    
    print("\n" + "=" * 60)
    print("TP TERMINÉ AVEC SUCCÈS!")
    print("=" * 60)
    print("\nFichiers générés:")
    print("  - activation_comparison.png")
    print("  - activation_grid.png")
    print("  - 6_activations.png")
    print("  - xor_loss.png")
    print("  - noisy_loss.png")
    print("  - confusion_matrix.png")
    print("  - roc_curve.png")
    print("  - hyperparameters_study.png")

if __name__ == "__main__":
    main()
