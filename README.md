# Reconnaissance de Caracteres EMNIST

Projet de reconnaissance de caracteres et de mots base sur le dataset EMNIST et un modele LeNet-5 modernise.

## Structure du projet

```
projet/
    train.py            # Script d'entrainement du modele
    recognize.py        # Script de reconnaissance de mots
    preprocessing.py    # Module de segmentation et preprocessing
    model/
        model.h5        # Modele entraine (genere apres entrainement)
        metadata.json   # Metadonnees du modele (genere apres entrainement)
    image_test/
        *.png / *.jpg   # Images a reconnaitre
    README.md
```

## Installation des dependances

```bash
pip install tensorflow numpy opencv-python pillow tensorflow-datasets
```

Ou avec un fichier requirements.txt :

```bash
pip install -r requirements.txt
```

Dependances principales :
- Python >= 3.10
- TensorFlow >= 2.10
- NumPy
- OpenCV (opencv-python)
- Pillow
- tensorflow-datasets

## Entrainement du modele

Pour entrainer le modele sur EMNIST ByClass (62 classes : 0-9, A-Z, a-z) :

```bash
python train.py
```

Le script va :
1. Telecharger automatiquement le dataset EMNIST ByClass
2. Preprocesser les images (orientation, normalisation)
3. Entrainer un modele LeNet-5 modernise
4. Sauvegarder le modele dans `model/model.h5`
5. Sauvegarder les metadonnees dans `model/metadata.json`

Duree estimee : 15-30 minutes selon le materiel.

## Utilisation de recognize.py

### Reconnaitre toutes les images du dossier image_test/

```bash
python recognize.py
```

### Reconnaitre une image specifique

```bash
python recognize.py chemin/vers/image.png
```

### Sortie

Le script affiche pour chaque image :
```
nom_image.png: mot_reconnu
```

## Format des images

Les images doivent :
- Contenir du texte (lettres et/ou chiffres) sur fond uniforme
- Etre en format PNG ou JPG
- Avoir un contraste suffisant entre le texte et le fond

Conseils pour de meilleurs resultats :
- Fond clair avec texte fonce (ou inverse)
- Caracteres bien espaces
- Ecriture lisible et droite
- Resolution suffisante (minimum ~50 pixels de hauteur par caractere)

## Classes reconnues

Le modele reconnait 62 classes :
- Chiffres : 0-9
- Lettres majuscules : A-Z
- Lettres minuscules : a-z

## Architecture du modele

LeNet-5 modernise avec :
- 3 couches de convolution (32, 64, 128 filtres)
- Batch Normalization apres chaque convolution
- Max Pooling
- 2 couches Dense (256, 128 neurones)
- Dropout pour la regularisation
- Sortie softmax sur 62 classes
