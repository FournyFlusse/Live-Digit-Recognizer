import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

loss_history = []
history_acc = []

# 1. Architecture du Réseau
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Couche de convolution 1 : 1 canal entrée (gris), 32 filtres, noyau 3x3
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        # Couche de convolution 2 : 32 entrées, 64 filtres, noyau 3x3
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        # Couche de convolution 3 : 64 entrées, 128 filtres, noyau 3x3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3)
        # Couche de sortie (Dense)
        self.fc1 = nn.Linear(1600, 128)
        self.fc2 = nn.Linear(128, 10)  # 10 classes (chiffres 0-9)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))  # Conv1 -> ReLU -> Pool
        x = F.relu(F.max_pool2d(self.conv2(x), 2))  # Conv2 -> ReLU -> Pool
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


# 2. Préparation des données
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_loader = torch.utils.data.DataLoader(
    datasets.MNIST('./data', train=True, download=True, transform=transform),
    batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(
    datasets.MNIST('./data', train=False, transform=transform),
    batch_size=1000, shuffle=True)

# 3. Initialisation
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()


def test():
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)

            test_loss += criterion(output, target).item()

            pred = output.argmax(dim=1, keepdim=True)

            correct += pred.eq(target.view_as(pred)).sum().item()

    # Calcul du pourcentage
    test_loss /= len(test_loader.dataset)  # Moyenne de la loss
    accuracy = 100. * correct / len(test_loader.dataset)

    print(f'\n[Test] Précision : {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n')
    return accuracy

# 4. Entraînement
def train(epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)  # Calcul de l'erreur

        loss_history.append(loss.item())

        loss.backward()
        optimizer.step()

        if batch_idx % 100 == 0:
            print(f"Epoch {epoch} [{batch_idx * 64}/{len(train_loader.dataset)}] Loss: {loss.item():.6f}")


import matplotlib.pyplot as plt


def visualize_predictions(model, device, num_images=5):
    test_loader = torch.utils.data.DataLoader(
        datasets.MNIST('./data', train=False, transform=transform),
        batch_size=num_images, shuffle=True)

    model.eval()  # Mode évaluation (désactive le dropout/batchnorm)
    data, target = next(iter(test_loader))
    data, target = data.to(device), target.to(device)

    output = model(data)
    pred = output.argmax(dim=1, keepdim=True)  # On prend l'indice avec la probabilité max

    # Affichage
    plt.figure(figsize=(12, 4))
    for i in range(num_images):
        plt.subplot(1, num_images, i + 1)
        plt.imshow(data[i].cpu().squeeze(), cmap='gray')
        color = "green" if pred[i].item() == target[i].item() else "red"
        plt.title(f"Pred: {pred[i].item()}\nRéel: {target[i].item()}", color=color)
        plt.axis('off')
    plt.show()


# Lancement
for epoch in range(1, 3):  # 2 époques pour tester
    train(epoch)
    acc = test()
    history_acc.append(acc)

#Sauvegarde du modèle
print("Sauvegarde du modèle...")
torch.save(model.state_dict(), 'model.pth')
print("Modèle sauvegardé sous 'model.pth' !")


#Visualisation des résultats
visualize_predictions(model, device)

plt.figure(figsize=(10, 5))
plt.plot(loss_history, label='Training Loss')
plt.title('Évolution de l\'erreur pendant l\'entraînement')
plt.xlabel('Itérations (Batchs)')
plt.ylabel('Loss (Erreur)')
plt.legend()
plt.grid(True)

plt.figure(figsize=(10, 5))
plt.plot(history_acc, label='Training Accuracy')
plt.title('Évolution de la précision pendant l\'entraîntement')
plt.xlabel('Époques')
plt.ylabel('Accuracy')
plt.xticks(range(1,11))
plt.legend()
plt.grid(True)
plt.show()