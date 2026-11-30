
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# 1. Preparation des donnees
X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


# 2. Construction du reseau MLP
class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 2)
        )

    def forward(self, x):
        return self.network(x)


# 3. Creation du modele
model = MLP()

# 4. Fonction de perte
criterion = nn.CrossEntropyLoss()

# 5. Optimiseur
optimizer = optim.Adam(model.parameters(), lr=0.01)


# 6. Entrainement
for epoch in range(500):

    predictions = model(X_train)

    loss = criterion(predictions, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch + 1}/500 - Loss: {loss.item():.4f}")


# 7. Evaluation
with torch.no_grad():

    predictions = model(X_test)

    predicted_classes = torch.argmax(predictions, dim=1)

    accuracy = (predicted_classes == y_test).float().mean()

    print("\nAccuracy:", round(accuracy.item() * 100, 2), "%")
