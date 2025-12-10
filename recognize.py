"""
Script de reconnaissance de caracteres et mots.
Charge le modele entraine et predit le contenu d'images.
"""

import os
import sys
import json
import glob

import numpy as np
from tensorflow import keras

from preprocessing import segment_image


def load_model_and_metadata(model_dir):
    """
    Charge le modele et ses metadonnees.
    
    Args:
        model_dir: Chemin vers le dossier contenant model.h5 et metadata.json.
        
    Returns:
        Tuple (model, metadata).
    """
    model_path = os.path.join(model_dir, 'model.h5')
    metadata_path = os.path.join(model_dir, 'metadata.json')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modele non trouve: {model_path}")
    
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadonnees non trouvees: {metadata_path}")
    
    model = keras.models.load_model(model_path)
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    return model, metadata


def predict_character(model, char_image, classes):
    """
    Predit la classe d'un caractere.
    
    Args:
        model: Modele Keras charge.
        char_image: Image preprocessee (1, 28, 28, 1).
        classes: Liste des classes (mapping index -> caractere).
        
    Returns:
        Caractere predit.
    """
    predictions = model.predict(char_image, verbose=0)
    predicted_class = np.argmax(predictions[0])
    return classes[predicted_class]


def recognize_word(image_path, model, classes):
    """
    Reconnait un mot ou nombre dans une image.
    
    Args:
        image_path: Chemin vers l'image.
        model: Modele Keras charge.
        classes: Liste des classes.
        
    Returns:
        Mot reconnu.
    """
    # Segmenter l'image en caracteres
    characters = segment_image(image_path)
    
    if not characters:
        return ""
    
    # Predire chaque caractere
    word = ""
    for char_image in characters:
        predicted_char = predict_character(model, char_image, classes)
        word += predicted_char
    
    return word


def get_test_images(image_dir):
    """
    Recupere la liste des images de test.
    
    Args:
        image_dir: Dossier contenant les images.
        
    Returns:
        Liste des chemins d'images.
    """
    extensions = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']
    images = []
    
    for ext in extensions:
        pattern = os.path.join(image_dir, ext)
        images.extend(glob.glob(pattern))
    
    return sorted(images)


def main():
    """
    Fonction principale de reconnaissance.
    """
    # Chemins
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, 'model')
    image_dir = os.path.join(script_dir, 'image_test')
    
    # Verifier si une image specifique est passee en argument
    if len(sys.argv) > 1:
        image_paths = [sys.argv[1]]
    else:
        image_paths = get_test_images(image_dir)
    
    if not image_paths:
        print("Aucune image trouvee dans image_test/")
        return
    
    # Charger le modele
    try:
        model, metadata = load_model_and_metadata(model_dir)
    except FileNotFoundError as e:
        print(str(e))
        return
    
    classes = metadata['classes']
    
    # Traiter chaque image
    for image_path in image_paths:
        image_name = os.path.basename(image_path)
        
        try:
            word = recognize_word(image_path, model, classes)
            print(f"{image_name}: {word}")
        except Exception as e:
            print(f"{image_name}: Erreur - {str(e)}")


if __name__ == '__main__':
    main()
