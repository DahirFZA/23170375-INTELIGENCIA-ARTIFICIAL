import tkinter as tk
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "red_digitos_cnn.keras"


class AppDigitosMNIST:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.root.title("Clasificador de Dígitos 0-9 (MNIST CNN)")

        self.canvas_size = 280
        self.canvas = tk.Canvas(
            root,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="black",
            highlightthickness=1,
            highlightbackground="#555555",
        )
        self.canvas.pack(padx=12, pady=(12, 6))

        # Imagen en memoria en escala de grises para capturar el trazo exacto
        self.imagen_pil = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.dibujo = ImageDraw.Draw(self.imagen_pil)

        self.ultimo_x = None
        self.ultimo_y = None
        self.radio_trazo = 12

        self.canvas.bind("<ButtonPress-1>", self.iniciar_trazo)
        self.canvas.bind("<B1-Motion>", self.dibujar)
        self.canvas.bind("<ButtonRelease-1>", self.fin_trazo)

        frame_botones = tk.Frame(root)
        frame_botones.pack(pady=6)

        tk.Button(frame_botones, text="Predecir", width=12, command=self.predecir).pack(side=tk.LEFT, padx=6)
        tk.Button(frame_botones, text="Limpiar", width=12, command=self.limpiar).pack(side=tk.LEFT, padx=6)

        self.lbl_resultado = tk.Label(root, text="Dibuja un número (0-9)", font=("Arial", 16, "bold"))
        self.lbl_resultado.pack(pady=(4, 2))

        self.lbl_confianza = tk.Label(root, text="Confianza: --", font=("Arial", 11))
        self.lbl_confianza.pack(pady=(0, 12))

    def iniciar_trazo(self, event):
        self.ultimo_x = event.x
        self.ultimo_y = event.y
        self._punto(event.x, event.y)

    def dibujar(self, event):
        if self.ultimo_x is not None and self.ultimo_y is not None:
            self.canvas.create_line(
                self.ultimo_x,
                self.ultimo_y,
                event.x,
                event.y,
                fill="white",
                width=self.radio_trazo * 2,
                capstyle=tk.ROUND,
                smooth=True,
            )
            self.dibujo.line(
                [self.ultimo_x, self.ultimo_y, event.x, event.y],
                fill=255,
                width=self.radio_trazo * 2,
                joint="curve",
            )
        self._punto(event.x, event.y)
        self.ultimo_x = event.x
        self.ultimo_y = event.y

    def _punto(self, x, y):
        r = self.radio_trazo
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.dibujo.ellipse([x - r, y - r, x + r, y + r], fill=255, outline=255)

    def fin_trazo(self, _event):
        self.ultimo_x = None
        self.ultimo_y = None

    def limpiar(self):
        self.canvas.delete("all")
        self.imagen_pil = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.dibujo = ImageDraw.Draw(self.imagen_pil)
        self.lbl_resultado.config(text="Dibuja un número (0-9)")
        self.lbl_confianza.config(text="Confianza: --")

    def _preparar_entrada(self):
        bbox = self.imagen_pil.getbbox()
        if bbox is None:
            return None

        # Recortar región del dígito y centrarla en un lienzo de 28x28 con margen (estilo MNIST)
        recorte = self.imagen_pil.crop(bbox)
        w, h = recorte.size
        lado = max(w, h)
        cuadro = Image.new("L", (lado, lado), color=0)
        cuadro.paste(recorte, ((lado - w) // 2, (lado - h) // 2))
        cuadro_con_margen = ImageOps.expand(cuadro, border=int(lado * 0.2), fill=0)

        img_28 = cuadro_con_margen.resize((28, 28), Image.Resampling.LANCZOS)
        arr = np.asarray(img_28, dtype=np.float32) / 255.0

        # Ajustar forma según lo que espere el modelo ((None, 28, 28, 1) o (None, 28, 28))
        input_shape = self.model.input_shape
        if len(input_shape) == 4:
            if input_shape[-1] == 1:
                arr = np.expand_dims(arr, axis=-1)
            arr = np.expand_dims(arr, axis=0)
        elif len(input_shape) == 3:
            arr = np.expand_dims(arr, axis=0)
        elif len(input_shape) == 2:
            arr = arr.reshape(1, -1)

        return arr

    def predecir(self):
        entrada = self._preparar_entrada()
        if entrada is None:
            self.lbl_resultado.config(text="Primero dibuja un dígito")
            self.lbl_confianza.config(text="Confianza: --")
            return

        preds = self.model.predict(entrada, verbose=0)[0]
        digito = int(np.argmax(preds))
        confianza = float(preds[digito]) * 100.0

        self.lbl_resultado.config(text=f"Predicción: {digito}")
        self.lbl_confianza.config(text=f"Confianza: {confianza:.2f}%")


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No se encontró el modelo en: {MODEL_PATH}")

    modelo = tf.keras.models.load_model(MODEL_PATH)
    root = tk.Tk()
    AppDigitosMNIST(root, modelo)
    root.mainloop()


if __name__ == "__main__":
    main()