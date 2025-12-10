"""
Script d'entrainement du modele LeNet-5 sur EMNIST ByClass.
Reconnaissance de 62 classes: 0-9, A-Z, a-z.
"""

import os
import json
from datetime import datetime

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def load_emnist_byclass():
    """
    Charge le dataset EMNIST ByClass via tensorflow_datasets.
    Retourne les donnees d'entrainement et de test.
    """
    import tensorflow_datasets as tfds
    
    ds_train, ds_test = tfds.load(
        'emnist/byclass',
        split=['train', 'test'],
        as_supervised=True,
        shuffle_files=True
    )
    
    x_train, y_train = [], []
    for image, label in tfds.as_numpy(ds_train):
        x_train.append(image)
        y_train.append(label)
    
    x_test, y_test = [], []
    for image, label in tfds.as_numpy(ds_test):
        x_test.append(image)
        y_test.append(label)
    
    x_train = np.array(x_train)
    y_train = np.array(y_train)
    x_test = np.array(x_test)
    y_test = np.array(y_test)
    
    return (x_train, y_train), (x_test, y_test)


def preprocess_data(x_train, y_train, x_test, y_test):
    """
    Preprocesse les donnees EMNIST:
    - Correction orientation (transpose + flip)
    - Normalisation [0, 1]
    - Reshape pour convolutions
    """
    # Gerer le cas ou les images ont deja le channel (28, 28, 1)
    if len(x_train.shape) == 4:
        x_train = x_train.squeeze(-1)
        x_test = x_test.squeeze(-1)
    
    # EMNIST est transpose par rapport a MNIST, corriger l'orientation
    x_train = np.transpose(x_train, (0, 2, 1))
    x_test = np.transpose(x_test, (0, 2, 1))
    
    # Normalisation
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Reshape pour le modele (N, 28, 28, 1)
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    return x_train, y_train, x_test, y_test


def build_lenet5_model(num_classes=62):
    """
    Construit un modele LeNet-5 modernise.
    """
    model = keras.Sequential([
        # Premiere couche de convolution
        layers.Conv2D(32, kernel_size=(5, 5), activation='relu', 
                      padding='same', input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Deuxieme couche de convolution
        layers.Conv2D(64, kernel_size=(5, 5), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Troisieme couche de convolution
        layers.Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        
        # Couches fully connected
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        
        # Couche de sortie
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def get_class_mapping():
    """
    Retourne le mapping des 62 classes EMNIST ByClass.
    0-9: chiffres
    10-35: A-Z (majuscules)
    36-61: a-z (minuscules)
    """
    classes = []
    # Chiffres 0-9
    for i in range(10):
        classes.append(str(i))
    # Majuscules A-Z
    for i in range(26):
        classes.append(chr(ord('A') + i))
    # Minuscules a-z
    for i in range(26):
        classes.append(chr(ord('a') + i))
    return classes


def train():
    """
    Fonction principale d'entrainement.
    """
    # Configuration
    epochs = 15
    batch_size = 128
    num_classes = 62
    
    # Chargement des donnees
    print("Chargement des donnees EMNIST...")
    (x_train, y_train), (x_test, y_test) = load_emnist_byclass()
    
    # Preprocessing
    print("Preprocessing des donnees...")
    x_train, y_train, x_test, y_test = preprocess_data(
        x_train, y_train, x_test, y_test
    )
    
    print(f"Donnees entrainement: {x_train.shape}")
    print(f"Donnees test: {x_test.shape}")
    
    # Construction du modele
    model = build_lenet5_model(num_classes)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=3,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6
        )
    ]
    
    # Entrainement
    print("Entrainement du modele...")
    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluation
    print("Evaluation sur le jeu de test...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Precision test: {test_accuracy:.4f}")
    
    # Sauvegarde du modele
    model_dir = os.path.join(os.path.dirname(__file__), 'model')
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, 'model.h5')
    model.save(model_path)
    print(f"Modele sauvegarde: {model_path}")
    
    # Sauvegarde des metadonnees
    metadata = {
        'date': datetime.now().isoformat(),
        'accuracy': float(test_accuracy),
        'loss': float(test_loss),
        'classes': get_class_mapping(),
        'num_classes': num_classes,
        'epochs_trained': len(history.history['loss']),
        'input_shape': [28, 28, 1],
        'dataset': 'emnist_byclass'
    }
    
    metadata_path = os.path.join(model_dir, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadonnees sauvegardees: {metadata_path}")


if __name__ == '__main__':
    train()
