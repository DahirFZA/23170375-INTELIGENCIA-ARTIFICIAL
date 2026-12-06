import os
import random
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset_figuras")
IMG_SIZE = 32
LATENT_DIM = 32
BATCH_SIZE = 64
EPOCHS = 25
LR = 1e-3
SEED = 42


def crear_vertices(centro, radio, lados, rotacion, estrella=False):
    total = lados * 2 if estrella else lados
    coords = []
    for idx in range(total):
        r = radio * (0.42 if estrella and idx % 2 == 1 else 1.0)
        angulo = rotacion + (2.0 * np.pi * idx) / total
        px = centro[0] + r * np.cos(angulo)
        py = centro[1] + r * np.sin(angulo)
        coords.append((px, py))
    return np.array(coords, dtype=np.int32)


def sintetizar_figuras(carpeta_salida, muestras_por_clase=800, resolucion=64):
    clases = {
        "circulo": None,
        "cuadrado": 4,
        "triangulo": 3,
        "rombo": 4,
        "estrella": 5,
    }
    rng = random.Random(SEED)
    for nombre, lados in clases.items():
        subcarpeta = os.path.join(carpeta_salida, nombre)
        os.makedirs(subcarpeta, exist_ok=True)
        for i in range(muestras_por_clase):
            lienzo = np.zeros((resolucion, resolucion), dtype=np.uint8)
            radio = rng.uniform(resolucion * 0.16, resolucion * 0.36)
            cx = rng.uniform(radio + 2, resolucion - radio - 2)
            cy = rng.uniform(radio + 2, resolucion - radio - 2)
            relleno = rng.random() < 0.55
            grosor = -1 if relleno else rng.randint(2, 4)

            if lados is None:
                cv2.circle(lienzo, (int(cx), int(cy)), int(radio), 255, grosor, cv2.LINE_AA)
            elif nombre == "rombo":
                pts = crear_vertices((cx, cy), radio, 4, np.pi / 4.0, estrella=False)
                if relleno:
                    cv2.fillPoly(lienzo, [pts], 255, cv2.LINE_AA)
                else:
                    cv2.polylines(lienzo, [pts], True, 255, grosor, cv2.LINE_AA)
            else:
                ang = rng.uniform(0.0, 2.0 * np.pi)
                pts = crear_vertices((cx, cy), radio, lados, ang, estrella=(nombre == "estrella"))
                if relleno:
                    cv2.fillPoly(lienzo, [pts], 255, cv2.LINE_AA)
                else:
                    cv2.polylines(lienzo, [pts], True, 255, grosor, cv2.LINE_AA)

            cv2.imwrite(os.path.join(subcarpeta, f"{nombre}_{i:04d}.png"), lienzo)


def resolver_carpeta_clases(ruta):
    actual = ruta
    while True:
        hijos = [d for d in os.listdir(actual) if os.path.isdir(os.path.join(actual, d))]
        if len(hijos) == 1:
            actual = os.path.join(actual, hijos[0])
        else:
            return actual


def normalizar_polaridad(tensor_img):
    return 1.0 - tensor_img if tensor_img.mean().item() > 0.5 else tensor_img


class FiguraAutoencoder(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Flatten(),
        )
        self.enc_fc = nn.Linear(64 * 4 * 4, latent_dim)

        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim, 64 * 4 * 4),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.1, inplace=True),
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.enc_conv(x)
        return self.enc_fc(h)

    def decode(self, z):
        h = self.dec_fc(z).view(-1, 64, 4, 4)
        return self.dec_conv(h)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


def preparar_datos():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not any(os.scandir(DATA_DIR)):
        sintetizar_figuras(os.path.join(DATA_DIR, "sintetico_v1"))

    raiz_clases = resolver_carpeta_clases(DATA_DIR)
    transformacion = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
        transforms.ToTensor(),
        transforms.Lambda(normalizar_polaridad),
    ])

    dataset_folder = datasets.ImageFolder(raiz_clases, transform=transformacion)
    etiquetas_nombre = dataset_folder.classes

    xs = torch.stack([dataset_folder[i][0] for i in range(len(dataset_folder))])
    ys = torch.tensor(dataset_folder.targets, dtype=torch.long)
    completo = TensorDataset(xs, ys)

    tam_val = max(1, int(0.15 * len(completo)))
    tam_train = len(completo) - tam_val
    generador = torch.Generator().manual_seed(SEED)
    train_ds, val_ds = random_split(completo, [tam_train, tam_val], generator=generador)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, etiquetas_nombre


def entrenar():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, nombres_clases = preparar_datos()
    modelo = FiguraAutoencoder(latent_dim=LATENT_DIM).to(dispositivo)
    criterio = nn.MSELoss()
    optimizador = optim.AdamW(modelo.parameters(), lr=LR, weight_decay=1e-4)

    curva_train = []
    curva_val = []

    for epoca in range(1, EPOCHS + 1):
        modelo.train()
        suma_train = 0.0
        for batch_x, _ in train_loader:
            batch_x = batch_x.to(dispositivo)
            optimizador.zero_grad()
            reconstruida, _ = modelo(batch_x)
            perdida = criterio(reconstruida, batch_x)
            perdida.backward()
            optimizador.step()
            suma_train += perdida.item() * batch_x.size(0)

        mse_train = suma_train / len(train_loader.dataset)
        curva_train.append(mse_train)

        modelo.eval()
        suma_val = 0.0
        with torch.no_grad():
            for batch_x, _ in val_loader:
                batch_x = batch_x.to(dispositivo)
                reconstruida, _ = modelo(batch_x)
                perdida_val = criterio(reconstruida, batch_x)
                suma_val += perdida_val.item() * batch_x.size(0)

        mse_val = suma_val / len(val_loader.dataset)
        curva_val.append(mse_val)
        print(f"Epoca {epoca:02d}/{EPOCHS:02d} | Train MSE: {mse_train:.5f} | Val MSE: {mse_val:.5f}")

    ruta_pesos = os.path.join(BASE_DIR, "pesos_autoencoder.pt")
    torch.save(modelo.state_dict(), ruta_pesos)

    guardar_grafica_perdidas(curva_train, curva_val)
    guardar_comparativa_muestras(modelo, val_loader, nombres_clases, dispositivo)
    evaluar_por_clase(modelo, val_loader, nombres_clases, dispositivo)


def evaluar_por_clase(modelo, val_loader, nombres_clases, dispositivo):
    modelo.eval()
    acum_error = {idx: [] for idx in range(len(nombres_clases))}
    with torch.no_grad():
        for xs, ys in val_loader:
            xs = xs.to(dispositivo)
            rec, _ = modelo(xs)
            error_muestra = ((rec - xs) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
            for err, lbl in zip(error_muestra, ys.numpy()):
                acum_error[int(lbl)].append(float(err))

    print("\nMSE promedio por figura en validacion:")
    for idx, nombre in enumerate(nombres_clases):
        vals = acum_error[idx]
        prom = float(np.mean(vals)) if vals else 0.0
        print(f"  - {nombre:<12}: {prom:.5f}")


def guardar_grafica_perdidas(curva_train, curva_val):
    epocas = range(1, len(curva_train) + 1)
    plt.figure(figsize=(8, 4))
    plt.plot(epocas, curva_train, label="Entrenamiento (MSE)")
    plt.plot(epocas, curva_val, label="Validacion (MSE)")
    plt.title("Evolucion del error de reconstruccion")
    plt.xlabel("Epoca")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "curva_mse.png"), dpi=120)
    plt.close()


def guardar_comparativa_muestras(modelo, val_loader, nombres_clases, dispositivo):
    modelo.eval()
    xs, ys = next(iter(val_loader))
    xs = xs[:6].to(dispositivo)
    ys = ys[:6].numpy()

    with torch.no_grad():
        rec, latentes = modelo(xs)

    orig_np = xs.squeeze(1).cpu().numpy()
    rec_np = rec.squeeze(1).cpu().numpy()
    lat_np = latentes.cpu().numpy()

    fig, axes = plt.subplots(3, 6, figsize=(14, 7))
    for col in range(6):
        axes[0, col].imshow(orig_np[col], cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(nombres_clases[int(ys[col])], fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].plot(lat_np[col], linewidth=1.2)
        axes[1, col].set_title("Latente 32D", fontsize=8)
        axes[1, col].set_xticks([])

        axes[2, col].imshow(rec_np[col], cmap="gray", vmin=0, vmax=1)
        axes[2, col].set_title("Reconstruida", fontsize=9)
        axes[2, col].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "muestras_reconstruidas.png"), dpi=120)
    plt.close()


if __name__ == "__main__":
    entrenar()