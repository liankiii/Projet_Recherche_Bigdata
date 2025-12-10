"""
Script d'evaluation du modele avec matrice de confusion.
Adapte pour 62 classes EMNIST.
"""

import os
import json

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report


def load_emnist_test():
    """
    Charge les donnees de test EMNIST.
    """
    import tensorflow_datasets as tfds
    
    ds_test = tfds.load(
        'emnist/byclass',
        split='test',
        as_supervised=True
    )
    
    x_test, y_test = [], []
    for image, label in tfds.as_numpy(ds_test):
        x_test.append(image)
        y_test.append(label)
    
    x_test = np.array(x_test)
    y_test = np.array(y_test)
    
    return x_test, y_test


def preprocess_data(x_test):
    """
    Preprocesse les donnees de test.
    """
    if len(x_test.shape) == 4:
        x_test = x_test.squeeze(-1)
    
    x_test = np.transpose(x_test, (0, 2, 1))
    x_test = x_test.astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    return x_test


def get_class_labels():
    """
    Retourne les labels des 62 classes.
    """
    labels = []
    for i in range(10):
        labels.append(str(i))
    for i in range(26):
        labels.append(chr(ord('A') + i))
    for i in range(26):
        labels.append(chr(ord('a') + i))
    return labels


def plot_confusion_matrix_full(cm, classes, save_path):
    """
    Affiche la matrice de confusion complete 62x62.
    Grande image pour voir tous les details.
    """
    plt.figure(figsize=(24, 20))
    
    # Normaliser par ligne (pourcentage par vraie classe)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)
    
    sns.heatmap(
        cm_normalized,
        annot=False,
        fmt='.1%',
        cmap='Blues',
        xticklabels=classes,
        yticklabels=classes,
        square=True,
        cbar_kws={'label': 'Proportion'}
    )
    
    plt.xlabel('Prediction', fontsize=12)
    plt.ylabel('Vraie classe', fontsize=12)
    plt.title('Matrice de confusion normalisee (62 classes)', fontsize=14)
    plt.xticks(fontsize=6, rotation=90)
    plt.yticks(fontsize=6, rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Matrice complete sauvegardee: {save_path}")


def plot_confusion_matrix_grouped(cm, classes, save_path):
    """
    Affiche une matrice de confusion groupee par type:
    - Chiffres (0-9)
    - Majuscules (A-Z)
    - Minuscules (a-z)
    """
    # Grouper les confusions
    groups = ['Chiffres\n(0-9)', 'Majuscules\n(A-Z)', 'Minuscules\n(a-z)']
    group_ranges = [(0, 10), (10, 36), (36, 62)]
    
    cm_grouped = np.zeros((3, 3), dtype=np.int64)
    
    for i, (start_i, end_i) in enumerate(group_ranges):
        for j, (start_j, end_j) in enumerate(group_ranges):
            cm_grouped[i, j] = cm[start_i:end_i, start_j:end_j].sum()
    
    # Normaliser
    cm_grouped_norm = cm_grouped.astype('float') / cm_grouped.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_grouped_norm,
        annot=True,
        fmt='.1%',
        cmap='Blues',
        xticklabels=groups,
        yticklabels=groups,
        square=True,
        annot_kws={'size': 14}
    )
    
    plt.xlabel('Prediction', fontsize=12)
    plt.ylabel('Vraie classe', fontsize=12)
    plt.title('Matrice de confusion par groupe', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Matrice groupee sauvegardee: {save_path}")


def plot_top_confusions(cm, classes, save_path, top_n=20):
    """
    Affiche les paires de classes les plus confondues.
    """
    # Trouver les confusions hors diagonale
    confusions = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                confusions.append((classes[i], classes[j], cm[i, j]))
    
    # Trier par nombre de confusions
    confusions.sort(key=lambda x: x[2], reverse=True)
    top_confusions = confusions[:top_n]
    
    # Creer le graphique
    labels = [f"'{c[0]}' -> '{c[1]}'" for c in top_confusions]
    values = [c[2] for c in top_confusions]
    
    plt.figure(figsize=(12, 8))
    bars = plt.barh(range(len(labels)), values, color='steelblue')
    plt.yticks(range(len(labels)), labels, fontsize=10)
    plt.xlabel('Nombre de confusions', fontsize=12)
    plt.title(f'Top {top_n} des confusions les plus frequentes', fontsize=14)
    plt.gca().invert_yaxis()
    
    # Ajouter les valeurs sur les barres
    for bar, val in zip(bars, values):
        plt.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                 str(val), va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Top confusions sauvegardees: {save_path}")


def plot_accuracy_per_class(cm, classes, save_path):
    """
    Affiche la precision par classe.
    """
    # Calculer la precision par classe
    accuracies = cm.diagonal() / cm.sum(axis=1)
    accuracies = np.nan_to_num(accuracies)
    
    # Couleurs par groupe
    colors = ['#2ecc71'] * 10 + ['#3498db'] * 26 + ['#9b59b6'] * 26
    
    plt.figure(figsize=(16, 6))
    bars = plt.bar(range(len(classes)), accuracies, color=colors)
    plt.xticks(range(len(classes)), classes, fontsize=8, rotation=0)
    plt.xlabel('Classe', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision par classe', fontsize=14)
    plt.ylim(0, 1.05)
    
    # Ligne moyenne
    mean_acc = np.mean(accuracies)
    plt.axhline(y=mean_acc, color='red', linestyle='--', label=f'Moyenne: {mean_acc:.2%}')
    plt.legend()
    
    # Legende des couleurs
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ecc71', label='Chiffres (0-9)'),
        Patch(facecolor='#3498db', label='Majuscules (A-Z)'),
        Patch(facecolor='#9b59b6', label='Minuscules (a-z)')
    ]
    plt.legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Precision par classe sauvegardee: {save_path}")


def print_worst_classes(cm, classes, n=10):
    """
    Affiche les classes avec les pires performances.
    """
    accuracies = cm.diagonal() / cm.sum(axis=1)
    accuracies = np.nan_to_num(accuracies)
    
    indices = np.argsort(accuracies)[:n]
    
    print(f"\n{n} classes avec la plus faible precision:")
    print("-" * 40)
    for idx in indices:
        print(f"  '{classes[idx]}' : {accuracies[idx]:.2%}")


def evaluate():
    """
    Fonction principale d'evaluation.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, 'model')
    output_dir = os.path.join(script_dir, 'evaluation')
    os.makedirs(output_dir, exist_ok=True)
    
    # Charger le modele
    model_path = os.path.join(model_dir, 'model.h5')
    if not os.path.exists(model_path):
        print(f"Modele non trouve: {model_path}")
        return
    
    print("Chargement du modele...")
    model = keras.models.load_model(model_path)
    
    # Charger les metadonnees
    metadata_path = os.path.join(model_dir, 'metadata.json')
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    classes = metadata['classes']
    
    # Charger les donnees de test
    print("Chargement des donnees de test...")
    x_test, y_test = load_emnist_test()
    x_test = preprocess_data(x_test)
    
    print(f"Donnees de test: {x_test.shape}")
    
    # Predictions
    print("Predictions en cours...")
    y_pred = model.predict(x_test, verbose=1)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Matrice de confusion
    print("Calcul de la matrice de confusion...")
    cm = confusion_matrix(y_test, y_pred_classes)
    
    # Metriques globales
    accuracy = np.sum(y_test == y_pred_classes) / len(y_test)
    print(f"\nPrecision globale: {accuracy:.4f}")
    
    # Generer les visualisations
    print("\nGeneration des visualisations...")
    
    plot_confusion_matrix_full(
        cm, classes, 
        os.path.join(output_dir, 'confusion_matrix_full.png')
    )
    
    plot_confusion_matrix_grouped(
        cm, classes,
        os.path.join(output_dir, 'confusion_matrix_grouped.png')
    )
    
    plot_top_confusions(
        cm, classes,
        os.path.join(output_dir, 'top_confusions.png')
    )
    
    plot_accuracy_per_class(
        cm, classes,
        os.path.join(output_dir, 'accuracy_per_class.png')
    )
    
    # Afficher les pires classes
    print_worst_classes(cm, classes)
    
    # Sauvegarder le rapport de classification
    report = classification_report(y_test, y_pred_classes, target_names=classes)
    report_path = os.path.join(output_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(f"Precision globale: {accuracy:.4f}\n\n")
        f.write(report)
    print(f"\nRapport de classification sauvegarde: {report_path}")
    
    print(f"\nToutes les visualisations sont dans: {output_dir}/")


if __name__ == '__main__':
    evaluate()
