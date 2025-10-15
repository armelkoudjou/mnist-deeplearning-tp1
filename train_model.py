import mlflow
import tensorflow as tf
import mlflow.tensorflow
from tensorflow import keras
import numpy as np
from tensorflow.keras import regularizers

#Variable pour les parametres

EPOCHS = 5
BATCH_SIZE = 128
DROPOUT_RATE = 0.2

#lancement de la session de suivi MLflow 

optimizers = {
    'SGD_with_momentum' : keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    'RMSprop': keras.optimizers.RMSprop(learning_rate=0.001),
    'Adam': keras.optimizers.Adam(learning_rate=0.001)
}


for opt_name, optimizer in optimizers.items():
    with mlflow.start_run(run_name=f"Optimizer_Comparison_{opt_name}"):
    #Enregistrement des parametres
        mlflow.log_param("optimizer", opt_name)
        mlflow.log_param("epochs",EPOCHS)
        mlflow.log_param("batch_size",BATCH_SIZE)
        mlflow.log_param("dropout_rate",DROPOUT_RATE)


        # Chargement du jeu de données MNIST
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

        # Normalisation des données
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0

        # Redimensionnement des images pour les réseaux fully-connected
        x_train = x_train.reshape(60000, 784)
        x_test = x_test.reshape(10000, 784)

        x_val = x_train[54000:]
        y_val = y_train[54000:]
        x_train = x_train[:54000]
        y_train = y_train[:54000]
        
        # Construction du modèle
        model = keras.Sequential([
            keras.layers.Dense(512, activation='relu', input_shape=(784,), kernel_regularizer=regularizers.l2(0.001)),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(DROPOUT_RATE),
            keras.layers.Dense(10, activation='softmax')
        ])

        # Compilation du modèle
        model.compile(
            optimizer= optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        # Entraînement du modèle
        history = model.fit(
            x_train,
            y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_data=(x_val,y_val),
            verbose=1
        )
        # Log des métriques à chaque époque
        for epoch in range(EPOCHS):
            mlflow.log_metric("accuracy", history.history["accuracy"][epoch], step=epoch)
            mlflow.log_metric("val_accuracy", history.history["val_accuracy"][epoch], step=epoch)
            mlflow.log_metric("loss", history.history["loss"][epoch], step=epoch)
            mlflow.log_metric("val_loss", history.history["val_loss"][epoch], step=epoch)

        # Évaluation du modèle
        test_loss, test_acc = model.evaluate(x_test, y_test)
        print(f"Précision sur les données de test : {test_acc:.4f}")

        #Enregistrement des metriques
        mlflow.log_metric("test_accuracy",test_acc)

        #Enregistrement du mode complet

        mlflow.keras.log_model(model, artifact_path=f"mnist_model_{opt_name}")
        print(f"[{opt_name}] Test accuracy: {test_acc:.4f}")