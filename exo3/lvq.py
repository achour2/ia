
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Generation des donnees
X, y = make_blobs(
    n_samples=1000,
    centers=2,
    n_features=2,
    cluster_std=1.5,
    random_state=42
)

# Separation entrainement / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Normalisation
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Conversion en tenseurs PyTorch
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)



class LVQ:

    def __init__(self, input_dim=2, num_classes=2,
                 prototypes_per_class=5):

        self.num_classes = num_classes
        self.prototypes_per_class = prototypes_per_class

        # Initialiser les prototypes
        self.prototypes = []
        self.prototype_labels = []

        for class_id in range(num_classes):

            # Recuperer les exemples de cette classe
            class_samples = X_train[y_train == class_id]

            # Choisir des exemples comme prototypes
            indices = torch.randperm(len(class_samples))[
                :prototypes_per_class
            ]

            selected = class_samples[indices]

            self.prototypes.append(selected)

            self.prototype_labels.extend(
                [class_id] * prototypes_per_class
            )

        self.prototypes = torch.cat(self.prototypes, dim=0)

        self.prototype_labels = torch.tensor(
            self.prototype_labels,
            dtype=torch.long
        )

    def predict(self, X):

        # Calculer les distances
        distances = torch.cdist(X, self.prototypes)

        # Trouver le prototype le plus proche
        nearest = torch.argmin(distances, dim=1)

        # Retourner la classe du prototype
        return self.prototype_labels[nearest]


    def train(self, X, y, epochs=50, learning_rate=0.03):

        for epoch in range(epochs):

            # Diminution du taux d'apprentissage
            lr = learning_rate * (1 - epoch / epochs)

            # Melanger les donnees
            indices = torch.randperm(len(X))

            for index in indices:

                sample = X[index]
                label = y[index]

                # Calculer les distances aux prototypes
                distances = torch.norm(
                    self.prototypes - sample,
                    dim=1
                )

                # Prototype le plus proche
                winner = torch.argmin(distances)

                # Classe du prototype gagnant
                winner_label = self.prototype_labels[winner]

                # Ajuster le prototype
                if winner_label == label:

                    # Bonne classe : rapprocher
                    self.prototypes[winner] += (
                        lr * (sample - self.prototypes[winner])
                    )

                else:

                    # Mauvaise classe : eloigner
                    self.prototypes[winner] -= (
                        lr * (sample - self.prototypes[winner])
                    )

            if (epoch + 1) % 10 == 0:
                predictions = self.predict(X)
                accuracy = (predictions == y).float().mean()

                print(
                    f"Epoch {epoch + 1}/{epochs} "
                    f"- Accuracy: {accuracy.item() * 100:.2f}%"
                )


    def train(self, X, y, epochs=50, learning_rate=0.03):

        for epoch in range(epochs):

            # Diminution du taux d'apprentissage
            lr = learning_rate * (1 - epoch / epochs)

            # Melanger les donnees
            indices = torch.randperm(len(X))

            for index in indices:

                sample = X[index]
                label = y[index]

                # Calculer les distances aux prototypes
                distances = torch.norm(
                    self.prototypes - sample,
                    dim=1
                )

                # Prototype le plus proche
                winner = torch.argmin(distances)

                # Classe du prototype gagnant
                winner_label = self.prototype_labels[winner]

                # Ajuster le prototype
                if winner_label == label:

                    # Bonne classe : rapprocher
                    self.prototypes[winner] += (
                        lr * (sample - self.prototypes[winner])
                    )

                else:

                    # Mauvaise classe : eloigner
                    self.prototypes[winner] -= (
                        lr * (sample - self.prototypes[winner])
                    )

            if (epoch + 1) % 10 == 0:
                predictions = self.predict(X)
                accuracy = (predictions == y).float().mean()

                print(
                    f"Epoch {epoch + 1}/{epochs} "
                    f"- Accuracy: {accuracy.item() * 100:.2f}%"
                )


# Creation du reseau
model = LVQ(
    input_dim=2,
    num_classes=2,
    prototypes_per_class=5
)

# Entrainement
model.train(X_train, y_train, epochs=50)

# Evaluation sur les donnees de test
with torch.no_grad():

    predictions = model.predict(X_test)

    accuracy = (predictions == y_test).float().mean()

    print("\nAccuracy finale :",
          round(accuracy.item() * 100, 2), "%")


# Visualisation des prototypes
plt.figure(figsize=(9, 7))

plt.scatter(
    X_train[:, 0],
    X_train[:, 1],
    c=y_train,
    cmap="coolwarm",
    alpha=0.35,
    label="Donnees d'entrainement"
)

plt.scatter(
    model.prototypes[:, 0].detach().numpy(),
    model.prototypes[:, 1].detach().numpy(),
    c=model.prototype_labels.numpy(),
    cmap="coolwarm",
    marker="X",
    s=200,
    edgecolors="black",
    label="Prototypes"
)

plt.title("Learning Vector Quantization (LVQ)")
plt.xlabel("Caracteristique 1")
plt.ylabel("Caracteristique 2")
plt.legend()
plt.show()
