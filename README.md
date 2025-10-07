"# mnist-deeplearning-tp1" 
# TP1 Deep Learning – Classification MNIST avec MLP

##  Objectif
Ce projet implémente un réseau de neurones fully-connected (MLP) pour la classification des chiffres manuscrits du jeu de données MNIST.

## Technologies utilisées
- Python 3.11
- TensorFlow / Keras
- NumPy

## Résultat
- Précision sur les données de test : **97.68 %**
- Modèle sauvegardé au format HDF5 : `mnist_model.h5`

##  Structure du projet
- `train_model.py` : script d'entraînement du modèle
- `mnist_model.h5` : modèle sauvegardé
- `README.md` : documentation du projet

##  Instructions d'exécution

### 1. Créer l’environnement Conda
```bash
conda create -n deeplearning python=3.11
conda activate deeplearning
