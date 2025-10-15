TP2 – Amélioration des Réseaux de Neurones Profonds
Ce second travail pratique vise à rendre les modèles de réseaux de neurones plus performants et robustes en appliquant des techniques avancées de diagnostic, régularisation, optimisation et normalisation.

🧩 Composantes et Objectifs
Composante	Objectif spécifique
Diagnostic de performance	Modification de la division des données pour inclure un ensemble de validation (dev) explicite, permettant de diagnostiquer les problèmes de haut biais (underfitting) et de haute variance (overfitting).
Régularisation	Implémentation de la régularisation L2 (weight decay) et de la couche Dropout pour réduire la variance et prévenir le surapprentissage.
Optimiseurs avancés	Utilisation et comparaison des algorithmes d'optimisation (Adam, SGD avec momentum, RMSprop) en utilisant MLflow pour le suivi des performances de chaque run.
Normalisation	Ajout de la couche Batch Normalization pour standardiser les activations, stabiliser et accélérer l'entraînement.
📁 Contenu du dépôt
model_training.py : script principal d'entraînement avec options de régularisation et normalisation

rapport_tp2.tex : rapport LaTeX compilable sur Overleaf

mlflow_logs/ : dossier contenant les logs et métriques des runs

figures/ : courbes de performance extraites de MLflow

README.md : ce fichier

📊 Résultats clés
Convergence accélérée avec Batch Normalization dès l’époque 2

Meilleure test accuracy obtenue avec SGD + BatchNorm : 97.71 %

Régularisation L2 + Dropout améliore la stabilité des courbes

MLflow utilisé pour suivre les paramètres, métriques et artefacts de chaque run