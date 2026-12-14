"""Clasificacion zero-shot con Gemma 3 4B-it y probas desde logits (C3)."""

import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score

from config import CLASES, RAIZ, SEMILLA

ETIQUETAS = ("Ofensivo", "Sarcastico", "Positivo")

COLUMNAS_SALIDA = [
    "id",
    "y_true",
    "y_pred",
    "p_of",
    "p_sa",
    "p_po",
    "respuesta_cruda",
    "valida",
]

_CIERRE = "Responde unicamente con una palabra: Ofensivo, Sarcastico o Positivo."

# PROMPT: texto unico usado en test. Estructura: rol (moderador de contenido experto), las tres
# definiciones de las clases (ofensivo, sarcastico, positivo) y la instruccion de responder con
# una sola palabra. Solo ASCII. Las variantes de VARIANTES_PROMPT se comparan unicamente en val.
PROMPT = (
    "Eres un moderador de contenido experto en memes. Observa la imagen, incluido su texto, "
    "y clasificala en una de tres categorias. "
    "Ofensivo: el meme es muy ofensivo o contiene odio, insultos o ataques a personas o grupos. "
    "Sarcastico: el meme usa ironia o sentido torcido para burlarse, sin ser ofensivo. "
    "Positivo: el meme es inofensivo, sin sarcasmo y transmite un sentimiento positivo. "
    + _CIERRE
)

VARIANTES_PROMPT: dict[str, str] = {
    "base": PROMPT,
    "breve": (
        "Eres un moderador de contenido experto. Clasifica este meme como Ofensivo (odio, "
        "insultos o ataques), Sarcastico (ironia o burla sin ofensa) o Positivo (inofensivo y "
        "de tono positivo). " + _CIERRE
    ),
    "prioridad": (
        "Eres un moderador de contenido experto en memes. Lee el texto de la imagen y "
        "considera su contexto visual. Si hay odio, insultos o ataques, responde Ofensivo. "
        "Si no hay ofensa pero el mensaje es ironico o burlon, responde Sarcastico. "
        "Si no hay ofensa ni sarcasmo y el tono es alegre o favorable, responde Positivo. "
        + _CIERRE
    ),
}


def preparar_credenciales_kaggle() -> None:
    """Si KAGGLE_KEY es un token nuevo (KGAT_...), lo expone como KAGGLE_API_TOKEN."""
    clave = os.environ.get("KAGGLE_KEY", "").strip()
    if clave.startswith("KGAT_") and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = clave


def cargar_gemma(handle: str = "google/gemma-3/transformers/gemma-3-4b-it"):
    """Descarga con kagglehub y carga (processor, modelo) en bfloat16.

    Gemma 3 desborda en fp16 (logits inf/NaN); en la T4 bf16 va emulado pero es estable.
    """
    import kagglehub
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration

    preparar_credenciales_kaggle()
    ruta = kagglehub.model_download(handle)
    processor = AutoProcessor.from_pretrained(ruta)
    modelo = Gemma3ForConditionalGeneration.from_pretrained(
        ruta, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
    return processor, modelo


def normalizar(texto: str) -> str:
    """Minusculas, sin tildes, solo letras y espacios."""
    descompuesto = unicodedata.normalize("NFKD", str(texto).lower())
    sin_tildes = "".join(c for c in descompuesto if not unicodedata.combining(c))
    return re.sub(r"[^a-z]+", " ", sin_tildes).strip()


def parsear_respuesta(texto: str) -> int | None:
    """Indice de la primera etiqueta encontrada, o None si es invalida."""
    limpio = normalizar(texto)
    mejor_pos, mejor_indice = None, None
    for indice, etiqueta in enumerate(ETIQUETAS):
        pos = limpio.find(normalizar(etiqueta))
        if pos >= 0 and (mejor_pos is None or pos < mejor_pos):
            mejor_pos, mejor_indice = pos, indice
    return mejor_indice


def ids_primer_token(processor) -> list[int]:
    """Ids del primer token de cada etiqueta (tres ids distintos).

    Las etiquetas se tokenizan sin espacio inicial: la respuesta del modelo arranca justo
    despues de "<start_of_turn>model\\n", donde no hay espacio previo.
    """
    ids = [
        processor.tokenizer.encode(etiqueta, add_special_tokens=False)[0] for etiqueta in ETIQUETAS
    ]
    assert len(set(ids)) == len(ETIQUETAS), f"Ids de primer token repetidos: {ids}"
    return ids


def probas_desde_logits(logits_primer_paso: torch.Tensor, ids: list[int]) -> np.ndarray:
    """Softmax restringido a los ids de las 3 etiquetas."""
    vector = logits_primer_paso.reshape(-1, logits_primer_paso.shape[-1])[0]
    return torch.softmax(vector[ids].float(), dim=0).cpu().numpy()


def clasificar_imagen(
    ruta: Path, processor, modelo, prompt: str = PROMPT, max_tokens: int = 10
) -> dict:
    """Clasifica una imagen: respuesta_cruda, y_pred, p_of, p_sa, p_po, valida."""
    with Image.open(ruta) as original:
        imagen = original.convert("RGB")
    mensajes = [
        {
            "role": "user",
            "content": [{"type": "image", "image": imagen}, {"type": "text", "text": prompt}],
        }
    ]
    entradas = processor.apply_chat_template(
        mensajes, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(modelo.device, dtype=modelo.dtype)
    largo = entradas["input_ids"].shape[-1]
    with torch.inference_mode():
        salida = modelo.generate(
            **entradas,
            max_new_tokens=max_tokens,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )
    respuesta = processor.decode(salida.sequences[0][largo:], skip_special_tokens=True)
    probas = probas_desde_logits(salida.scores[0], ids_primer_token(processor))
    assert np.isfinite(probas).all(), f"Probas no finitas (desborde numerico): {probas}"
    indice = parsear_respuesta(respuesta)
    return {
        "respuesta_cruda": respuesta,
        "y_pred": -1 if indice is None else indice,
        "p_of": float(probas[0]),
        "p_sa": float(probas[1]),
        "p_po": float(probas[2]),
        "valida": 0 if indice is None else 1,
    }


def _unir(previo: pd.DataFrame, nuevos: list[dict]) -> pd.DataFrame:
    """Une predicciones previas y nuevas con columnas enteras estables."""
    partes = [p for p in (previo, pd.DataFrame(nuevos, columns=COLUMNAS_SALIDA)) if len(p)]
    if not partes:
        return pd.DataFrame(columns=COLUMNAS_SALIDA)
    tabla = pd.concat(partes, ignore_index=True)[COLUMNAS_SALIDA]
    return tabla.astype({"y_true": int, "y_pred": int, "valida": int})


def _indice_clase(clase) -> int:
    """Convierte la columna `clase` (indice o nombre) a indice 0..2."""
    return CLASES.index(clase) if isinstance(clase, str) else int(clase)


def ejecutar(
    splits: pd.DataFrame,
    particion: str,
    processor,
    modelo,
    ruta_salida: Path,
    prompt: str = PROMPT,
    guardar_cada: int = 50,
    limite: int | None = None,
) -> pd.DataFrame:
    """Recorre una particion, guarda cada `guardar_cada` y reanuda."""
    filas = splits[splits["particion"] == particion]
    if limite is not None and limite < len(filas):
        filas = filas.sample(n=limite, random_state=SEMILLA).sort_index()
    ruta_salida = Path(ruta_salida)
    if ruta_salida.exists():
        previo = pd.read_csv(ruta_salida)
    else:
        previo = pd.DataFrame(columns=COLUMNAS_SALIDA)
    hechos = set(previo["id"].astype(str))
    pendientes = filas[~filas["id"].astype(str).isin(hechos)]
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    nuevos: list[dict] = []
    for _, fila in pendientes.iterrows():
        prediccion = clasificar_imagen(RAIZ / fila["ruta_imagen"], processor, modelo, prompt)
        nuevos.append({"id": fila["id"], "y_true": _indice_clase(fila["clase"]), **prediccion})
        if len(nuevos) % guardar_cada == 0:
            _unir(previo, nuevos).to_csv(ruta_salida, index=False)
    resultado = _unir(previo, nuevos)
    resultado.to_csv(ruta_salida, index=False)
    return resultado[resultado["id"].astype(str).isin(set(filas["id"].astype(str)))]


def evaluar_variantes(
    splits: pd.DataFrame, processor, modelo, carpeta: Path, limite: int = 150
) -> dict:
    """Corre cada variante de prompt en una submuestra de val: f1_macro e invalidas_pct."""
    resultados = {}
    for nombre, prompt in VARIANTES_PROMPT.items():
        pred = ejecutar(
            splits,
            "val",
            processor,
            modelo,
            Path(carpeta) / f"vlm_val_{nombre}.csv",
            prompt=prompt,
            limite=limite,
        )
        f1 = f1_score(
            pred["y_true"], pred["y_pred"], labels=[0, 1, 2], average="macro", zero_division=0
        )
        resultados[nombre] = {
            "f1_macro": float(f1),
            "invalidas_pct": float(100.0 * (pred["valida"] == 0).mean()),
        }
    return resultados
