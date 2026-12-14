"""OCR con EasyOCR, limpieza de texto y CER contra text_corrected (C1)."""

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from config import CACHE, MIN_CARACTERES_TEXTO, RAIZ, TOKEN_SIN_TEXTO


def limpiar_texto(texto: str) -> str:
    """Colapsa espacios y quita caracteres de control."""
    if not isinstance(texto, str):
        return ""
    sin_control = "".join(" " if unicodedata.category(c).startswith("C") else c for c in texto)
    return " ".join(sin_control.split())


def es_sin_texto(texto: str, minimo: int = MIN_CARACTERES_TEXTO) -> bool:
    """True si el texto limpio tiene menos de `minimo` caracteres alfanumericos."""
    return sum(c.isalnum() for c in limpiar_texto(texto)) < minimo


def _crear_lector():
    """Crea el lector EasyOCR en ingles, con GPU si hay."""
    import easyocr
    import torch

    return easyocr.Reader(["en"], gpu=torch.cuda.is_available())


def _leer_imagen(ruta: Path) -> np.ndarray | None:
    """Primer cuadro de la imagen en RGB (algunos memes son GIF animados); None si no se lee."""
    from PIL import Image

    try:
        with Image.open(ruta) as imagen:
            imagen.seek(0)
            return np.asarray(imagen.convert("RGB"))
    except (OSError, ValueError):
        return None


def _guardar_atomico(tabla: pd.DataFrame, ruta: Path) -> None:
    """Escribe el CSV en un archivo temporal y lo renombra, para no dejarlo truncado."""
    temporal = ruta.with_name(ruta.name + ".tmp")
    tabla.to_csv(temporal, index=False)
    temporal.replace(ruta)


def extraer_ocr(
    splits: pd.DataFrame,
    ruta_salida: Path = CACHE / "ocr.csv",
    reanudar: bool = True,
    guardar_cada: int = 100,
) -> pd.DataFrame:
    """Corre EasyOCR sobre todas las imagenes y guarda cache/ocr.csv."""
    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    filas = []
    if reanudar and ruta_salida.exists():
        previo = pd.read_csv(ruta_salida, keep_default_na=False, dtype={"id": str})
        filas = previo.to_dict("records")
    hechos = {fila["id"] for fila in filas}
    pendientes = splits[~splits["id"].isin(hechos)]
    lector = _crear_lector() if len(pendientes) else None
    for nuevos, (id_, ruta) in enumerate(
        zip(pendientes["id"], pendientes["ruta_imagen"], strict=True), start=1
    ):
        imagen = _leer_imagen(RAIZ / ruta)
        crudo = "" if imagen is None else " ".join(lector.readtext(imagen, detail=0))
        texto = limpiar_texto(crudo)
        sin_texto = es_sin_texto(texto)
        filas.append(
            {
                "id": id_,
                "texto_ocr": TOKEN_SIN_TEXTO if sin_texto else texto,
                "sin_texto": int(sin_texto),
            }
        )
        if nuevos % guardar_cada == 0:
            _guardar_atomico(pd.DataFrame(filas), ruta_salida)
    ocr = pd.DataFrame(filas, columns=["id", "texto_ocr", "sin_texto"])
    ocr = ocr.set_index("id").loc[splits["id"]].reset_index()
    _guardar_atomico(ocr, ruta_salida)
    return ocr


def cer(prediccion: str, referencia: str) -> float:
    """Character error rate (Levenshtein / largo de la referencia)."""
    if not referencia:
        return 0.0 if not prediccion else 1.0
    anterior = list(range(len(referencia) + 1))
    for i, a in enumerate(prediccion, start=1):
        actual = [i]
        for j, b in enumerate(referencia, start=1):
            actual.append(min(anterior[j] + 1, actual[j - 1] + 1, anterior[j - 1] + (a != b)))
        anterior = actual
    return anterior[-1] / len(referencia)


def evaluar_cer(ocr: pd.DataFrame, memotion: pd.DataFrame) -> dict:
    """Resumen de CER con el esquema de cer_ocr.json (compara en minusculas)."""
    union = ocr.merge(memotion[["id", "text_corrected"]], on="id", how="inner")
    valores = [
        cer(
            "" if sin_texto else limpiar_texto(prediccion).lower(),
            limpiar_texto(referencia).lower(),
        )
        for prediccion, sin_texto, referencia in zip(
            union["texto_ocr"], union["sin_texto"], union["text_corrected"], strict=True
        )
    ]
    return {
        "cer_medio": float(np.mean(valores)) if valores else 0.0,
        "cer_mediana": float(np.median(valores)) if valores else 0.0,
        "n": len(valores),
        "pct_sin_texto": float(100 * ocr["sin_texto"].mean()) if len(ocr) else 0.0,
    }
