import io
import os
import shutil
import subprocess
import tempfile
import urllib.parse
import cv2
import numpy as np
import requests
from PIL import Image, ImageEnhance, ImageFilter
import gradio as gr


def medir_nitidez(imagen_pil):
    """Calcula nitidez mediante la varianza del Laplaciano."""
    gris = cv2.cvtColor(np.array(imagen_pil.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gris, cv2.CV_64F).var())


def mejorar_imagen_modelo1(imagen_pil):
    """Modelo 1 de mejora: upscaling controlado, realce de bordes y contraste."""
    img = imagen_pil.convert("RGB")
    w, h = img.size
    escala = min(1024 / max(w, h), 1.5)
    if escala > 1.0:
        img = img.resize((int(w * escala), int(h * escala)), Image.Resampling.LANCZOS)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.8, percent=170, threshold=2))
    img = ImageEnhance.Sharpness(img).enhance(1.35)
    img = ImageEnhance.Contrast(img).enhance(1.12)
    img = ImageEnhance.Color(img).enhance(1.15)
    return img


def _aplicar_estilo_local(base_pil, estilo_elegido):
    """Transformaciones visuales claras para Anime, Estilo Ghibli y Boceto."""
    rgb = np.array(base_pil.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if estilo_elegido == "Boceto":
        gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        invertido = 255 - gris
        desenfoque = cv2.GaussianBlur(invertido, (25, 25), 0)
        denom = np.clip(255 - desenfoque, 1, 255).astype(np.float32)
        boceto = np.clip((gris.astype(np.float32) * 256.0) / denom, 0, 255).astype(np.uint8)
        trazos = cv2.adaptiveThreshold(gris, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 6)
        combinado = np.minimum(boceto, trazos)
        return Image.fromarray(combinado).convert("RGB")

    if estilo_elegido == "Estilo Ghibli":
        suave = cv2.bilateralFilter(bgr, d=11, sigmaColor=90, sigmaSpace=90)
        suave = cv2.GaussianBlur(suave, (0, 0), 1.2)
        hsv = cv2.cvtColor(suave, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.22, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * 1.06, 0, 255)
        ghibli_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        calido = ghibli_bgr.astype(np.float32)
        calido[..., 2] = np.clip(calido[..., 2] * 1.08, 0, 255)
        calido[..., 1] = np.clip(calido[..., 1] * 1.04, 0, 255)
        calido[..., 0] = np.clip(calido[..., 0] * 0.94, 0, 255)
        return Image.fromarray(cv2.cvtColor(calido.astype(np.uint8), cv2.COLOR_BGR2RGB))

    # Estilo Anime: cel-shading (cuantización de color) + contorno marcado
    color_suave = cv2.pyrMeanShiftFiltering(bgr, sp=12, sr=24)
    niveles = 8
    factor = 256 // niveles
    cuantizada = (color_suave // factor) * factor + factor // 2
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bordes = cv2.adaptiveThreshold(gris, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 4)
    bordes_bgr = cv2.cvtColor(bordes, cv2.COLOR_GRAY2BGR)
    anime_bgr = cv2.bitwise_and(cuantizada, bordes_bgr)
    return Image.fromarray(cv2.cvtColor(anime_bgr, cv2.COLOR_BGR2RGB))


def estilizar_imagen_modelo2(imagen_pil, estilo_elegido, aplicar_mejora, usar_remoto=False):
    """Modelo 2: aplica mejora opcional y estilización a Anime, Estilo Ghibli o Boceto."""
    actual = mejorar_imagen_modelo1(imagen_pil) if aplicar_mejora else imagen_pil.convert("RGB")

    if usar_remoto and estilo_elegido != "Boceto":
        try:
            prompts = {
                "Anime": "anime illustration, vibrant colors, crisp lineart, cel shaded",
                "Estilo Ghibli": "studio ghibli style, hand painted scenery, soft warm lighting",
            }
            buf = io.BytesIO()
            pequena = actual.copy()
            pequena.thumbnail((640, 640))
            pequena.save(buf, format="JPEG", quality=85)
            q = urllib.parse.quote(prompts.get(estilo_elegido, prompts["Anime"]))
            url = f"https://image.pollinations.ai/prompt/{q}?width={pequena.width}&height={pequena.height}&nologo=true&model=flux"
            resp = requests.post(url, data=buf.getvalue(), headers={"Content-Type": "image/jpeg"}, timeout=20)
            if resp.status_code == 200 and "image" in resp.headers.get("Content-Type", ""):
                rem = Image.open(io.BytesIO(resp.content)).convert("RGB")
                return rem.resize(actual.size, Image.Resampling.LANCZOS)
        except Exception:
            pass

    return _aplicar_estilo_local(actual, estilo_elegido)


def procesar_video(ruta_video, estilo_elegido, aplicar_mejora, max_fps=12):
    """Procesa un video fotograma a fotograma y conserva el audio con ffmpeg."""
    temp_dir = tempfile.mkdtemp(prefix="portaretrato_vid_")
    frames_out = os.path.join(temp_dir, "out")
    os.makedirs(frames_out, exist_ok=True)

    cap = cv2.VideoCapture(ruta_video)
    fps_orig = cap.get(cv2.CAP_PROP_FPS) or 24.0
    fps_salida = min(fps_orig, float(max_fps))
    paso = max(1, int(round(fps_orig / fps_salida)))

    idx_lectura = 0
    idx_guardado = 0
    nitidez_antes = []
    nitidez_despues = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx_lectura % paso == 0:
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            nitidez_antes.append(medir_nitidez(pil_frame))
            procesada = estilizar_imagen_modelo2(pil_frame, estilo_elegido, aplicar_mejora, usar_remoto=False)
            nitidez_despues.append(medir_nitidez(procesada))
            bgr_out = cv2.cvtColor(np.array(procesada), cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(frames_out, f"frame_{idx_guardado:05d}.png"), bgr_out)
            idx_guardado += 1
        idx_lectura += 1
    cap.release()

    if idx_guardado == 0:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise RuntimeError("No se pudieron extraer fotogramas del video.")

    video_sin_audio = os.path.join(temp_dir, "sin_audio.mp4")
    video_final = os.path.join(temp_dir, "portaretrato_salida.mp4")

    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps_salida),
            "-i", os.path.join(frames_out, "frame_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
            video_sin_audio,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    mux = subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_sin_audio, "-i", ruta_video,
            "-c:v", "copy", "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0?",
            "-shortest", video_final,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    salida_ruta = video_final if mux.returncode == 0 and os.path.exists(video_final) else video_sin_audio
    prom_antes = float(np.mean(nitidez_antes)) if nitidez_antes else 0.0
    prom_despues = float(np.mean(nitidez_despues)) if nitidez_despues else 0.0
    return salida_ruta, prom_antes, prom_despues


def ejecutar_portaretrato(imagen_entrada, video_entrada, estilo_elegido, mejorar_calidad, usar_remoto, historial):
    """Procesa foto o video sin mezclar sus salidas en el marco."""
    try:
        if video_entrada is not None:
            ruta_vid, n_antes, n_despues = procesar_video(video_entrada, estilo_elegido, mejorar_calidad)
            frame_hist = Image.open(
                os.path.join(os.path.dirname(ruta_vid), "out", "frame_00000.png")
            ).convert("RGB")
            estado = (
                f"Video listo | Estilo: {estilo_elegido} | Mejora: {'Sí' if mejorar_calidad else 'No'} | "
                f"Nitidez prom.: {n_antes:.1f} -> {n_despues:.1f}"
            )
            nuevo_hist = historial + [(frame_hist, f"Video ({estilo_elegido})")]
            return gr.update(), ruta_vid, estado, nuevo_hist

        if imagen_entrada is not None:
            img_pil = Image.open(imagen_entrada).convert("RGB")
            n_antes = medir_nitidez(img_pil)
            img_salida = estilizar_imagen_modelo2(img_pil, estilo_elegido, mejorar_calidad, usar_remoto=usar_remoto)
            n_despues = medir_nitidez(img_salida)
            estado = (
                f"Foto lista | Estilo: {estilo_elegido} | Mejora: {'Sí' if mejorar_calidad else 'No'} | "
                f"Nitidez: {n_antes:.1f} -> {n_despues:.1f}"
            )
            nuevo_hist = historial + [(img_salida, f"Foto ({estilo_elegido})")]
            return img_salida, gr.update(), estado, nuevo_hist

        return None, None, "Sube una foto o un video antes de proyectar.", historial
    except Exception as e:
        return None, None, f"Error: {str(e)}", historial


def limpiar_marco():
    return None, None, "", [], []


with gr.Blocks(title="Portaretrato Digital IA") as interfaz:
    gr.Markdown("# Portaretrato Digital con Mejora y Cambio de Estilo")
    gr.Markdown(
        "Sube una **foto** o un **video**, activa la **mejora de calidad** y elige el estilo "
        "**Anime**, **Estilo Ghibli** o **Boceto**."
    )

    estado_galeria = gr.State([])

    with gr.Row():
        with gr.Column(scale=1):
            entrada_imagen = gr.Image(type="filepath", label="1A. Subir Foto")
            entrada_video = gr.Video(label="1B. O Subir Video")
            selector_estilo = gr.Dropdown(
                choices=["Anime", "Estilo Ghibli", "Boceto"],
                value="Estilo Ghibli",
                label="2. Estilo del Portaretrato",
            )
            casilla_mejora = gr.Checkbox(
                value=True,
                label="3. Mejorar calidad / nitidez",
            )
            casilla_remoto = gr.Checkbox(
                value=False,
                label="Usar estilización remota en fotos (si falla usa modo local)",
            )
            with gr.Row():
                boton_proyectar = gr.Button("Proyectar en Portaretrato", variant="primary")
                boton_limpiar = gr.Button("Limpiar")

            estado_texto = gr.Textbox(label="Estado y métrica de nitidez", interactive=False)

        with gr.Column(scale=2):
            salida_imagen = gr.Image(label="Foto Estilizada", height=420)
            salida_video = gr.Video(label="Video Estilizado")

    galeria = gr.Gallery(label="Historial del Portaretrato", columns=4, height=200, object_fit="cover")

    boton_proyectar.click(
        fn=ejecutar_portaretrato,
        inputs=[entrada_imagen, entrada_video, selector_estilo, casilla_mejora, casilla_remoto, estado_galeria],
        outputs=[salida_imagen, salida_video, estado_texto, galeria],
    ).then(
        fn=lambda g: g,
        inputs=[galeria],
        outputs=[estado_galeria],
    )

    boton_limpiar.click(
        fn=limpiar_marco,
        inputs=[],
        outputs=[salida_imagen, salida_video, estado_texto, galeria, estado_galeria],
    )


if __name__ == "__main__":
    interfaz.launch(theme=gr.themes.Base())
