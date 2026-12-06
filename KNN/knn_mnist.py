#Zavala Arredondo Dahir Fernando
#23170375
# Tarea 10 - KNN con un dataset de al menos 10k registros (MNIST: 70,000 imagenes)
import os
import time
import numpy as np
import matplotlib

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def cargar_datos():
    """Carga MNIST (70k registros) y aplana cada imagen 28x28 a un vector de 784."""
    import tensorflow as tf
    (x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.mnist.load_data()
    X = np.concatenate([x_tr, x_te]).reshape(-1, 784).astype("float32") / 255.0
    y = np.concatenate([y_tr, y_te])
    return X, y


def main():
    X, y = cargar_datos()
    print(f"Registros totales: {len(X)} | Caracteristicas: {X.shape[1]}")

    # 1. Division entrenamiento / prueba (80% / 20%)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 2. Reduccion de dimensionalidad con PCA (acelera KNN sin perder casi precision)
    pca = PCA(n_components=50, random_state=42)
    X_tr_p = pca.fit_transform(X_tr)
    X_te_p = pca.transform(X_te)

    # 3. Elegir el mejor k con validacion cruzada (sobre un subconjunto para que sea rapido)
    valores_k = [1, 3, 5, 7, 9, 11]
    subset = slice(0, 10000)
    precisiones = []
    for k in valores_k:
        knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        score = cross_val_score(knn, X_tr_p[subset], y_tr[subset], cv=5).mean()
        precisiones.append(score)
        print(f"k = {k:<2} -> precision CV = {score * 100:.2f}%")
    mejor_k = valores_k[int(np.argmax(precisiones))]
    print(f"\nMejor k: {mejor_k}")

    # 4. Entrenar con todo el set de entrenamiento y evaluar en prueba
    knn = KNeighborsClassifier(n_neighbors=mejor_k, n_jobs=-1)
    knn.fit(X_tr_p, y_tr)
    inicio = time.perf_counter()
    y_pred = knn.predict(X_te_p)
    print(f"Prediccion de {len(X_te_p)} muestras en {time.perf_counter() - inicio:.1f} s")
    print(f"Precision en prueba: {accuracy_score(y_te, y_pred) * 100:.2f}%\n")
    print(classification_report(y_te, y_pred, digits=4))

    # 5. Graficas: precision vs k y matriz de confusion
    fig, ejes = plt.subplots(1, 2, figsize=(13, 5))
    ejes[0].plot(valores_k, [p * 100 for p in precisiones], marker="o")
    ejes[0].set_xlabel("k (numero de vecinos)")
    ejes[0].set_ylabel("Precision CV (%)")
    ejes[0].set_title("Seleccion de k")
    ejes[0].grid(True)
    ConfusionMatrixDisplay(confusion_matrix(y_te, y_pred)).plot(ax=ejes[1], colorbar=False)
    ejes[1].set_title(f"Matriz de confusion (k={mejor_k})")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "resultados_knn.png"), dpi=150)
    print("Grafica guardada en KNN/resultados_knn.png")


if __name__ == "__main__":
    main()
