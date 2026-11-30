import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler


# Generation des donnees
X, y = make_blobs(
    n_samples=600,
    centers=4,
    n_features=2,
    cluster_std=0.8,
    random_state=42
)

# Normalisation
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Conversion en tenseur PyTorch
X = torch.tensor(X, dtype=torch.float32)

print("Nombre de donnees :", len(X))
print("Dimensions :", X.shape)


class KohonenLayer:

    def __init__(self, rows=10, cols=10, input_dim=2):

        self.rows = rows
        self.cols = cols

        # Initialisation des poids
        indices = torch.randperm(600)[:rows * cols]
        self.weights = X[indices].clone()

        # Position de chaque neurone dans la grille
        positions = torch.stack(
            torch.meshgrid(
                torch.arange(rows),
                torch.arange(cols),
                indexing="ij"
            ),
            dim=-1
        ).reshape(-1, 2).float()

        self.positions = positions

    def forward(self, sample):

        # Calcul des distances
        distances = torch.norm(
            self.weights - sample,
            dim=1
        )

        # Recherche du neurone gagnant
        winner = torch.argmin(distances)

        return winner



    def train(self, data, epochs=50):

        learning_rate = 0.3
        initial_sigma = max(self.rows, self.cols) / 2

        for epoch in range(epochs):

            # Diminution progressive du taux d'apprentissage
            lr = learning_rate * (1 - epoch / epochs)

            sigma = initial_sigma * (1 - epoch / epochs)
            sigma = max(sigma, 0.1)

            # Melanger les donnees
            indices = torch.randperm(len(data))

            for index in indices:

                sample = data[index]

                # Trouver le neurone gagnant
                winner = self.forward(sample)

                winner_position = self.positions[winner]

                # Distance entre les neurones de la grille
                grid_distances = torch.sum(
                    (self.positions - winner_position) ** 2,
                    dim=1
                )

                # Fonction de voisinage
                influence = torch.exp(
                    -grid_distances / (2 * sigma ** 2)
                )

                # Mise a jour des poids
                self.weights += (
                    lr
                    * influence.unsqueeze(1)
                    * (sample - self.weights)
                )

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}")



# Creation du reseau
som = KohonenLayer(rows=10, cols=10)

# Entrainement
som.train(X, epochs=50)

# Calcul de l'erreur de quantification
with torch.no_grad():
    distances = torch.cdist(X, som.weights)
    quantization_error = distances.min(dim=1).values.mean()

print("Erreur de quantification :", quantization_error.item())

# Visualisation
weights = som.weights.detach().numpy().reshape(10, 10, 2)

plt.figure(figsize=(9, 7))

# Afficher les donnees
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    cmap="viridis",
    alpha=0.35,
    label="Donnees"
)

# Afficher les neurones et leurs connexions
for i in range(10):
    plt.plot(weights[i, :, 0], weights[i, :, 1], "r-")
    plt.plot(weights[:, i, 0], weights[:, i, 1], "r-")

plt.scatter(
    weights[:, :, 0],
    weights[:, :, 1],
    c="red",
    s=15
)

plt.title("Carte de Kohonen (SOM)")
plt.xlabel("Caracteristique 1")
plt.ylabel("Caracteristique 2")
plt.show()
