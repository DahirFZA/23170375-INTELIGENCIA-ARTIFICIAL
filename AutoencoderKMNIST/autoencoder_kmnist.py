import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

AQUI = os.path.dirname(os.path.abspath(__file__))

# 1. Configuración del dispositivo e hiperparámetros
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 128
epochs = 5
learning_rate = 1e-3

# 2. Carga y preprocesamiento de datos (KMNIST)
transform = transforms.Compose([
    transforms.ToTensor(),  # Convierte las imágenes a rango [0, 1]
])

train_dataset = datasets.KMNIST(
    root=os.path.join(AQUI, "data"), train=True, download=True, transform=transform
)
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)


# 3. Definición de la Arquitectura del Autoencoder Convolucional
class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()

        # --- ENCODER ---
        # Entrada: [B, 1, 28, 28]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),   # [B, 16, 14, 14]
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # [B, 32, 7, 7]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=7),                       # [B, 64, 1, 1] (Espacio Latente)
        )

        # --- DECODER ---
        # Entrada: [B, 64, 1, 1]
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=7),              # [B, 32, 7, 7]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),  # [B, 16, 14, 14]
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),   # [B, 1, 28, 28]
            nn.Sigmoid(),                                           # Valores entre 0 y 1
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# Instanciar modelo, función de pérdida y optimizador
model = ConvAutoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 4. Bucle de Entrenamiento
print("Iniciando entrenamiento del Autoencoder Convolucional (KMNIST)...")
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for data in train_loader:
        img, _ = data  # Aprendizaje no supervisado: no se usan las etiquetas
        img = img.to(device)

        output = model(img)
        loss = criterion(output, img)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * img.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"Época [{epoch + 1}/{epochs}], Pérdida (MSE): {epoch_loss:.4f}")

print("¡Entrenamiento finalizado con éxito!")
torch.save(model.state_dict(), os.path.join(AQUI, "autoencoder_kmnist.pth"))

# 5. Evaluación y visualización en 3 filas: Original | Latente (Bar) | Reconstruida
test_dataset = datasets.KMNIST(
    root=os.path.join(AQUI, "data"), train=False, download=True, transform=transform
)
test_loader = DataLoader(dataset=test_dataset, batch_size=5, shuffle=True)

model.eval()
with torch.no_grad():
    images, labels = next(iter(test_loader))
    images = images.to(device)

    latent_space = model.encoder(images)
    latent_vector = latent_space.view(latent_space.size(0), -1)
    reconstructed = model(images)

images_np = images.cpu().numpy()
latent_vector_np = latent_vector.cpu().numpy()
reconstructed_np = reconstructed.cpu().numpy()

class_names = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]

fig, axes = plt.subplots(3, 5, figsize=(15, 8))

for i in range(5):
    axes[0, i].imshow(images_np[i, 0], cmap="gray")
    axes[0, i].axis("off")
    axes[0, i].set_title(f"Original:\n{class_names[labels[i]]}", fontsize=10, fontweight="bold")

    axes[1, i].bar(range(64), latent_vector_np[i], color="teal", alpha=0.8)
    axes[1, i].set_xlim(0, 64)
    axes[1, i].set_title("Vector Latente (64D)", fontsize=10)
    axes[1, i].tick_params(axis="both", which="both", bottom=False, top=False, labelbottom=False)

    axes[2, i].imshow(reconstructed_np[i, 0], cmap="gray")
    axes[2, i].axis("off")
    axes[2, i].set_title("Reconstruida", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(AQUI, "reconstrucciones_kmnist.png"), dpi=120)
plt.close("all")