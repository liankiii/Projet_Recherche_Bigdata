"""
Module de preprocessing et segmentation d'images.
Detecte et extrait les caracteres individuels d'une image.
"""

import cv2
import numpy as np


def load_image(image_path):
    """
    Charge une image depuis un chemin.
    Retourne l'image en couleur BGR.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Impossible de charger l'image: {image_path}")
    return image


def to_grayscale(image):
    """
    Convertit une image en niveaux de gris.
    """
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def binarize(gray_image):
    """
    Binarise une image en niveaux de gris avec Otsu.
    """
    _, binary = cv2.threshold(
        gray_image, 0, 255, 
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return binary


def find_character_contours(binary_image):
    """
    Trouve les contours des caracteres dans une image binaire.
    Retourne les boites englobantes triees de gauche a droite.
    """
    contours, _ = cv2.findContours(
        binary_image, 
        cv2.RETR_EXTERNAL, 
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    # Filtrer les contours trop petits (bruit)
    min_area = 0
    bounding_boxes = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= min_area:
            x, y, w, h = cv2.boundingRect(contour)
            # Filtrer les contours avec des proportions aberrantes
            aspect_ratio = w / h if h > 0 else 0
            if 0.1 < aspect_ratio < 10 and w > 5 and h > 5:
                bounding_boxes.append((x, y, w, h))
    
    # Trier de gauche a droite (ordre de lecture)
    bounding_boxes.sort(key=lambda box: box[0])
    
    return bounding_boxes


def segment_by_projection(gray_image, proj_threshold=0.05, min_char_width=8, 
                          close_kernel=(3, 3), close_iter=1):
    """
    Segmente une image en utilisant la projection verticale.
    Optimise pour du texte blanc sur fond noir.
    
    Args:
        gray_image: Image en niveaux de gris.
        proj_threshold: Seuil normalise pour detecter les caracteres (0.05 = 5% du max).
        min_char_width: Largeur minimale d'un caractere en pixels.
        close_kernel: Taille du kernel pour l'operation morphologique CLOSE.
        close_iter: Nombre d'iterations pour CLOSE.
        
    Returns:
        Liste de bounding boxes (x, y, w, h) triees de gauche a droite.
    """
    # Flou leger pour reduire le bruit
    blur = cv2.GaussianBlur(gray_image, (3, 3), 0)
    
    # Binarisation avec THRESH_BINARY (pas INV) pour avoir fond=0, texte=255
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Fermeture morphologique pour combler les trous dans les caracteres
    kernel = np.ones(close_kernel, np.uint8)
    binary_closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    
    # Projection verticale : somme des pixels par colonne
    vertical_proj = np.sum(binary_closed, axis=0)
    
    # Normaliser la projection
    max_proj = np.max(vertical_proj)
    if max_proj == 0:
        return []
    proj_norm = vertical_proj / max_proj
    
    # Detecter les segments de caracteres (colonnes au-dessus du seuil)
    in_char = False
    start_x = 0
    segments = []
    
    for i, val in enumerate(proj_norm):
        if val >= proj_threshold and not in_char:
            # Debut d'un caractere
            in_char = True
            start_x = i
        elif val < proj_threshold and in_char:
            # Fin d'un caractere
            in_char = False
            width = i - start_x
            if width >= min_char_width:
                segments.append((start_x, i))
    
    # Gerer le cas ou le dernier caractere va jusqu'au bord
    if in_char:
        width = len(proj_norm) - start_x
        if width >= min_char_width:
            segments.append((start_x, len(proj_norm)))
    
    # Convertir en bounding boxes (x, y, w, h)
    h_img = gray_image.shape[0]
    bounding_boxes = []
    
    for (x_start, x_end) in segments:
        # Trouver les limites verticales du caractere dans cette colonne
        char_slice = binary_closed[:, x_start:x_end]
        rows_with_content = np.any(char_slice > 0, axis=1)
        
        if np.any(rows_with_content):
            y_indices = np.where(rows_with_content)[0]
            y_start = y_indices[0]
            y_end = y_indices[-1] + 1
        else:
            y_start = 0
            y_end = h_img
        
        x = x_start
        y = y_start
        w = x_end - x_start
        h = y_end - y_start
        
        bounding_boxes.append((x, y, w, h))
    
    return bounding_boxes


def extract_and_preprocess_character(gray_image, bbox):
    """
    Extrait un caractere depuis une boite englobante et le preprocesse.
    Retourne une image 28x28 normalisee prete pour le modele.
    """
    x, y, w, h = bbox
    
    # Extraire la region
    char_image = gray_image[y:y+h, x:x+w].copy()
    
    # Inverser si le fond est clair (EMNIST attend fond noir, caractere blanc)
    mean_val = np.mean(char_image)
    if mean_val > 127:
        char_image = 255 - char_image
    
    # Calculer la taille cible en conservant le ratio
    target_size = 20
    if h > w:
        new_h = target_size
        new_w = max(1, int(w * target_size / h))
    else:
        new_w = target_size
        new_h = max(1, int(h * target_size / w))
    
    # Redimensionner
    char_resized = cv2.resize(char_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Creer une image 28x28 avec padding pour centrer le caractere
    canvas = np.zeros((28, 28), dtype=np.uint8)
    
    # Calculer les offsets pour centrer
    offset_x = (28 - new_w) // 2
    offset_y = (28 - new_h) // 2
    
    # Placer le caractere au centre
    canvas[offset_y:offset_y+new_h, offset_x:offset_x+new_w] = char_resized
    
    # Normaliser entre 0 et 1
    normalized = canvas.astype('float32') / 255.0
    
    # Reshape pour le modele (1, 28, 28, 1)
    model_input = normalized.reshape(1, 28, 28, 1)
    
    return model_input


def segment_image(image_path, use_projection=True, proj_threshold=0.05, min_char_width=8):
    """
    Segmente une image contenant plusieurs caracteres.
    
    Args:
        image_path: Chemin vers l'image a segmenter.
        use_projection: Si True, utilise la projection verticale (meilleur pour texte blanc/noir).
                       Si False, utilise la detection de contours classique.
        proj_threshold: Seuil pour la projection (0.05 = 5% du max).
        min_char_width: Largeur minimale d'un caractere.
        
    Returns:
        Liste d'images preprocessees (1, 28, 28, 1) dans l'ordre de lecture.
    """
    # Charger l'image
    image = load_image(image_path)
    
    # Convertir en niveaux de gris
    gray = to_grayscale(image)
    
    if use_projection:
        # Utiliser la segmentation par projection verticale
        bounding_boxes = segment_by_projection(
            gray, 
            proj_threshold=proj_threshold, 
            min_char_width=min_char_width
        )
    else:
        # Methode classique par contours
        # Optionnel: leger flou pour reduire le bruit
        gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Binariser
        binary = binarize(gray_blur)
        
        # Optionnel: dilatation pour connecter les parties de caracteres
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.dilate(binary, kernel, iterations=1)
        
        # Trouver les contours des caracteres
        bounding_boxes = find_character_contours(binary)
    
    if not bounding_boxes:
        return []
    
    # Extraire et preprocesser chaque caractere
    characters = []
    for bbox in bounding_boxes:
        char_image = extract_and_preprocess_character(gray, bbox)
        characters.append(char_image)
    
    return characters


def preprocess_single_character(image_path):
    """
    Preprocesse une image contenant un seul caractere.
    
    Args:
        image_path: Chemin vers l'image.
        
    Returns:
        Image preprocessee (1, 28, 28, 1) prete pour le modele.
    """
    # Charger l'image
    image = load_image(image_path)
    
    # Convertir en niveaux de gris
    gray = to_grayscale(image)
    
    # Inverser si necessaire
    mean_val = np.mean(gray)
    if mean_val > 127:
        gray = 255 - gray
    
    # Redimensionner en 28x28
    resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    
    # Normaliser
    normalized = resized.astype('float32') / 255.0
    
    # Reshape pour le modele
    model_input = normalized.reshape(1, 28, 28, 1)
    
    return model_input
