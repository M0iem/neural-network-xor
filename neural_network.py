"""
TP - Implémentation d'un Mini Réseau de Neurones avec NumPy
Auteur: [Votre Nom]
Date: [Date]
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integrate
from sklearn.model_selection import train_test_split

# ==============================================================================
# Partie A: Fonctions d'activation et visualisation
# ==============================================================================

def sigmoid(x, stable=True):
    """
    Fonction sigmoid avec version stable numériquement
    """
    if stable:
        return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """Dérivée de la fonction sigmoid"""
    s = sigmoid(x)
    return s * (1 - s)

def tanh(x):
    """Fonction tangente hyperbolique"""
    return np.tanh(x)

def tanh_derivative(x):
    """Dérivée de tanh"""
    return 1 - np.tanh(x)**2

def relu(x):
    """Fonction ReLU"""
    return np.maximum(0, x)

def relu_derivative(x):
    """Dérivée de ReLU"""
    return np.where(x > 0, 1, 0)

def leaky_relu(x, alpha=0.1):
    """Fonction Leaky ReLU"""
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivative(x, alpha=0.1):
    """Dérivée de Leaky ReLU"""
    return np.where(x > 0, 1, alpha)

def softplus(x):
    """Fonction Softplus"""
    return np.log(1 + np.exp(x))

def elu(x, alpha=1.0):
    """Fonction ELU"""
    return np.where(x > 0, x, alpha * (np.exp(x) - 1))

# Dictionnaires des fonctions d'activation
activations = {
    "Relu": relu,
    "Sigmoid": sigmoid,
    "Sigmoid_stable": lambda x: sigmoid(x, stable=True),
    "Tanh": tanh,
    "LeakyRelu": leaky_relu,
    "Softplus": softplus,
    "ELU": elu
}

d_activations = {
    "Relu": relu_derivative,
    "Sigmoid": sigmoid_derivative,
    "Sigmoid_stable": sigmoid_derivative,
    "Tanh": tanh_derivative,
    "LeakyRelu": leaky_relu_derivative,
    "Softplus": sigmoid,  # derivative of softplus is sigmoid
    "ELU": lambda x: np.where(x > 0, 1, np.exp(x))
}

# Couleurs et marqueurs pour les graphiques
colors = {
    "Relu": "tab:blue",
    "Sigmoid": "tab:orange",
    "Sigmoid_stable": "tab:green",
    "Tanh": "tab:red",
    "LeakyRelu": "tab:purple",
    "Softplus": "tab:brown",
    "ELU": "tab:pink"
}

markers = {
    "Relu": "o",
    "Sigmoid": "s",
    "Sigmoid_stable": "^",
    "Tanh": "v",
    "LeakyRelu": "D",
    "Softplus": "x",
    "ELU": "*"
}

# ==============================================================================
# Partie I: Visualisation des fonctions d'activation
# ==============================================================================

def plot_activations():
    """
    Crée deux visualisations:
    1. Comparaison des 4 fonctions sur une figure
    2. Grille 2x2 de sous-figures
    """
    # Création du dataset
    x = np.linspace(-3, 3, 600)
    
    # Sélection des 4 fonctions principales
    selected_activations = ["Relu", "Sigmoid", "Tanh", "LeakyRelu"]
    
    # Figure 1: Comparaison sur une seule figure
    plt.figure(figsize=(12, 8))
    for act_name in selected_activations:
        y = activations[act_name](x)
        plt.plot(x, y, label=act_name, color=colors[act_name], 
                marker=markers[act_name], markevery=50, markersize=6)
    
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
    
    for i, act_name in enumerate(selected_activations):
        ax = axes_flat[i]
        y = activations[act_name](x)
        ax.plot(x, y, label=act_name, color=colors[act_name], 
               marker=markers[act_name], markevery=50, markersize=5)
        ax.set_title(f"$f(x) = {act_name}$", fontsize=12)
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

def plot_6_activations():
    """
    Extension: Visualisation des 6 fonctions d'activation
    """
    x = np.linspace(-3, 3, 600)
    all_activations = list(activations.keys())
    
    # Figure unique avec 6 courbes
    plt.figure(figsize=(14, 8))
    for act_name in all_activations:
        y = activations[act_name](x)
        plt.plot(x, y, label=act_name, color=colors.get(act_name, 'gray'),
                marker=markers.get(act_name, '.'), markevery=50, markersize=5)
    
    plt.title("Comparaison des 6 fonctions d'activation", fontsize=14)
    plt.xlabel("x", fontsize=12)
    plt.ylabel("f(x)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    plt.savefig('6_activations_comparison.png', dpi=150)
    plt.show()
    
    # Grille 2x3
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes_flat = axes.ravel()
    
    for i, act_name in enumerate(all_activations):
        ax = axes_flat[i]
        y = activations[act_name](x)
        ax.plot(x, y, label=act_name, color=colors.get(act_name, 'gray'),
               marker=markers.get(act_name, '.'), markevery=40, markersize=4)
        ax.set_title(f"$f(x) = {act_name}$", fontsize=12)
        ax.set_xlabel("x", fontsize=10)
        ax.set_ylabel("f(x)", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        ax.legend(loc='best')
    
    plt.suptitle("6 fonctions d'activation - Vue individuelle", fontsize=14)
    plt.tight_layout()
    plt.savefig('6_activations_grid.png', dpi=150)
    plt.show()

# ==============================================================================
# Partie V: Mini Réseau de Neurones pour XOR
# ==============================================================================

def initialize_parameters(input_dim, hidden_dim, output_dim, seed=42):
    """
    Initialisation des paramètres du réseau
    """
    np.random.seed(seed)
    
    W1 = np.random.randn(input_dim, hidden_dim) * 0.5
    b1 = np.zeros((1, hidden_dim))
    W2 = np.random.randn(hidden_dim, output_dim) * 0.5
    b2 = np.zeros((1, output_dim))
    
    return W1, b1, W2, b2

def forward(X, W1, b1, W2, b2, f_act_hid, f_act_out):
    """
    Propagation avant
    """
    Z1 = X @ W1 + b1
    A1 = f_act_hid(Z1)
    Z2 = A1 @ W2 + b2
    y_hat = f_act_out(Z2)
    
    cache = (X, Z1, A1, Z2, y_hat)
    return y_hat, cache

def mse_loss(y_hat, y):
    """
    Mean Squared Error
    """
    return np.mean((y_hat - y) ** 2)

def backward(X, y, y_hat, cache, d_act_hid, d_act_out):
    """
    Rétropropagation
    """
    X, Z1, A1, Z2, _ = cache
    N = y.shape[0]
    
    # Gradient de la perte par rapport à y_hat
    dY = 2 * (y_hat - y) / N
    
    # Couche de sortie
    dZ2 = dY * d_act_out(Z2)
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    
    # Couche cachée
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * d_act_hid(Z1)
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    
    return dW1, db1, dW2, db2

def train(X, y, W1, b1, W2, b2, lr=0.8, epochs=2000, 
          f_act_hid=tanh, f_act_out=sigmoid,
          d_act_hid=tanh_derivative, d_act_out=sigmoid_derivative,
          verbose=True):
    """
    Fonction d'entraînement
    """
    losses = []
    
    for epoch in range(epochs):
        # Forward
        y_hat, cache = forward(X, W1, b1, W2, b2, f_act_hid, f_act_out)
        
        # Loss
        loss = mse_loss(y_hat, y)
        losses.append(loss)
        
        # Backward
        dW1, db1, dW2, db2 = backward(X, y, y_hat, cache, d_act_hid, d_act_out)
        
        # Update
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
        
        if verbose and epoch % 500 == 0:
            print(f"Epoch {epoch:4d}) Loss = {loss:.6f}")
    
    return W1, b1, W2, b2, losses

def plot_loss_curve(losses, title="Convergence de la loss (MSE)"):
    """
    Visualisation de la courbe de convergence
    """
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title(title, fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss (MSE)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Pour mieux voir la convergence
    plt.tight_layout()
    plt.savefig('loss_curve.png', dpi=150)
    plt.show()

def create_xor_dataset():
    """
    Création du dataset XOR
    """
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)
    return X, y

def train_xor():
    """
    Entraînement du réseau sur XOR
    """
    print("=" * 60)
    print("ENTRAÎNEMENT DU RÉSEAU SUR LE PROBLÈME XOR")
    print("=" * 60)
    
    # Dataset
    X, y = create_xor_dataset()
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"X:\n{X}")
    print(f"y:\n{y}")
    
    # Paramètres
    input_dim = 2
    hidden_dim = 3
    output_dim = 1
    
    # Initialisation
    W1, b1, W2, b2 = initialize_parameters(input_dim, hidden_dim, output_dim)
    print(f"\nW1 shape: {W1.shape}, b1 shape: {b1.shape}")
    print(f"W2 shape: {W2.shape}, b2 shape: {b2.shape}")
    
    # Choix des activations
    f_act_hid = tanh
    d_act_hid = tanh_derivative
    f_act_out = sigmoid
    d_act_out = sigmoid_derivative
    
    # Entraînement
    print("\n" + "-" * 40)
    print("DÉBUT DE L'ENTRAÎNEMENT")
    print("-" * 40)
    
    W1t, b1t, W2t, b2t, losses = train(
        X, y, W1, b1, W2, b2,
        lr=0.8, epochs=4000,
        f_act_hid=f_act_hid, f_act_out=f_act_out,
        d_act_hid=d_act_hid, d_act_out=d_act_out
    )
    
    # Visualisation de la loss
    plot_loss_curve(losses)
    
    # Prédictions
    y_pred, _ = forward(X, W1t, b1t, W2t, b2t, f_act_hid, f_act_out)
    y_classes = (y_pred >= 0.5).astype(int)
    
    print("\n" + "-" * 40)
    print("RÉSULTATS FINAUX")
    print("-" * 40)
    print(f"Vérité terrain:\n{y.T[0]}")
    print(f"Probabilités:\n{y_pred.T[0]}")
    print(f"Classes prédites:\n{y_classes.T[0]}")
    
    # Accuracy
    accuracy = np.mean(y_classes == y)
    print(f"\nAccuracy: {accuracy:.4f}")
    
    return W1t, b1t, W2t, b2t, losses

# ==============================================================================
# Partie B: Dataset bruité et évaluation
# ==============================================================================

def make_noisy_xor(n=10, noise=0.08, flip=0.05, seed=42):
    """
    Génère un dataset XOR bruité
    """
    np.random.seed(seed)
    
    # Points de base XOR
    points = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    labels = np.array([0, 1, 1, 0])
    
    # Duplication
    X = np.repeat(points, n, axis=0)
    y = np.repeat(labels, n, axis=0).reshape(-1, 1)
    
    # Ajout de bruit gaussien
    X += np.random.randn(X.shape[0], X.shape[1]) * noise
    
    # Inversion des labels aléatoire
    flip_mask = np.random.rand(X.shape[0]) < flip
    y[flip_mask] = 1 - y[flip_mask]
    
    return X, y

def confusion_matrix(y_true, y_pred):
    """
    Calcule la matrice de confusion
    """
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    return TP, TN, FP, FN

def classification_metrics(y_true, y_pred):
    """
    Calcule les métriques de classification
    """
    TP, TN, FP, FN = confusion_matrix(y_true, y_pred)
    
    accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-10)
    precision = TP / (TP + FP + 1e-10)
    recall = TP / (TP + FN + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    
    return accuracy, precision, recall, f1, (TP, TN, FP, FN)

def roc_curve(y_true, y_score):
    """
    Calcule la courbe ROC
    """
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
    """
    Trace la courbe ROC
    """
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
    
    # Calcul de l'AUC
    auc = integrate.trapezoid(TPR, FPR)
    plt.text(0.6, 0.2, f'AUC = {auc:.4f}', fontsize=14, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"))
    
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=150)
    plt.show()
    
    return auc

def plot_confusion_matrix(TP, TN, FP, FN):
    """
    Visualise la matrice de confusion
    """
    cm = np.array([[TN, FP], [FN, TP]])
    
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Matrice de Confusion', fontsize=14)
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Classe 0', 'Classe 1'], fontsize=12)
    plt.yticks(tick_marks, ['Classe 0', 'Classe 1'], fontsize=12)
    
    # Ajout des valeurs dans les cases
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", 
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=16)
    
    plt.ylabel('Vérité terrain', fontsize=12)
    plt.xlabel('Prédiction', fontsize=12)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()

def train_noisy_xor():
    """
    Entraînement sur le dataset bruité et évaluation complète
    """
    print("\n" + "=" * 60)
    print("ENTRAÎNEMENT SUR DATASET XOR BRUITÉ")
    print("=" * 60)
    
    # Génération du dataset bruité
    print("\nGénération du dataset bruité...")
    X, y = make_noisy_xor(n=80, noise=0.08, flip=0.05, seed=42)
    print(f"Dataset shape: {X.shape}, Labels shape: {y.shape}")
    
    # Split train/test
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Initialisation
    W1, b1, W2, b2 = initialize_parameters(2, 3, 1, seed=43)
    
    # Entraînement
    print("\n" + "-" * 40)
    print("ENTRAÎNEMENT DU MODÈLE")
    print("-" * 40)
    
    f_act_hid = tanh
    d_act_hid = tanh_derivative
    f_act_out = sigmoid
    d_act_out = sigmoid_derivative
    
    W1t, b1t, W2t, b2t, losses = train(
        X_train, y_train, W1, b1, W2, b2,
        lr=0.5, epochs=10000,
        f_act_hid=f_act_hid, f_act_out=f_act_out,
        d_act_hid=d_act_hid, d_act_out=d_act_out,
        verbose=True
    )
    
    plot_loss_curve(losses, "Convergence de la loss sur dataset bruité")
    
    # Prédictions sur le test
    y_pred, _ = forward(X_test, W1t, b1t, W2t, b2t, f_act_hid, f_act_out)
    y_pred_class = (y_pred >= 0.5).astype(int)
    y_score = y_pred.flatten()
    y_true = y_test.flatten()
    
    # Métriques
    accuracy, precision, recall, f1, (TP, TN, FP, FN) = classification_metrics(y_true, y_pred_class)
    
    print("\n" + "-" * 40)
    print("ÉVALUATION DU MODÈLE")
    print("-" * 40)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"TP={TP}, TN={TN}, FP={FP}, FN={FN}")
    
    # Visualisation
    plot_confusion_matrix(TP, TN, FP, FN)
    auc = plot_roc_curve(y_test, y_score)
    print(f"AUC = {auc:.4f}")
    
    return W1t, b1t, W2t, b2t, losses

# ==============================================================================
# Étude de l'influence des paramètres
# ==============================================================================

def study_hyperparameters():
    """
    Étude de l'influence des hyperparamètres
    """
    print("\n" + "=" * 60)
    print("ÉTUDE DE L'INFLUENCE DES HYPERPARAMÈTRES")
    print("=" * 60)
    
    X, y = create_xor_dataset()
    
    # Test différents taux d'apprentissage
    print("\n--- Influence du taux d'apprentissage ---")
    learning_rates = [0.01, 0.1, 0.5, 1.0, 2.0]
    results = []
    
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
        results.append((lr, final_loss))
        print(f"LR={lr:4.2f}: Loss finale={final_loss:.6f}")
    
    # Visualisation
    plt.figure(figsize=(10, 6))
    lrs, final_losses = zip(*results)
    plt.bar(range(len(lrs)), final_losses)
    plt.xticks(range(len(lrs)), [f"{l:.2f}" for l in lrs])
    plt.xlabel("Learning Rate", fontsize=12)
    plt.ylabel("Loss finale", fontsize=12)
    plt.title("Influence du taux d'apprentissage", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('lr_study.png', dpi=150)
    plt.show()
    
    # Test différents nombres de neurones cachés
    print("\n--- Influence du nombre de neurones cachés ---")
    hidden_sizes = [1, 2, 3, 5, 10, 20]
    results_hidden = []
    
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
        results_hidden.append((h_size, final_loss))
        print(f"Hidden={h_size:2d}: Loss finale={final_loss:.6f}")
    
    # Test différentes fonctions d'activation
    print("\n--- Influence de la fonction d'activation ---")
    activation_functions = {
        'Sigmoid': (sigmoid, sigmoid_derivative),
        'Tanh': (tanh, tanh_derivative),
        'ReLU': (relu, relu_derivative),
        'LeakyReLU': (leaky_relu, leaky_relu_derivative)
    }
    
    results_act = []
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
        results_act.append((act_name, final_loss))
        print(f"{act_name:10s}: Loss finale={final_loss:.6f}")

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    """
    Fonction principale exécutant toutes les parties du TP
    """
    print("\n" + "=" * 60)
    print("TP - IMPLÉMENTATION D'UN RÉSEAU DE NEURONES")
    print("=" * 60)
    
    # Partie A: Visualisation
    print("\n[1] Visualisation des fonctions d'activation...")
    plot_activations()
    plot_6_activations()
    
    # Partie V: XOR
    print("\n[2] Résolution du problème XOR...")
    train_xor()
    
    # Partie B: Dataset bruité
    print("\n[3] Évaluation sur dataset bruité...")
    train_noisy_xor()
    
    # Étude hyperparamètres
    print("\n[4] Étude des hyperparamètres...")
    study_hyperparameters()
    
    print("\n" + "=" * 60)
    print("TP TERMINÉ !")
    print("=" * 60)

if __name__ == "__main__":
    main()
