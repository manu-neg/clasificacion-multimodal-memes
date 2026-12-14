"""Constantes y rutas compartidas del Proyecto 2."""

import os
import random
from pathlib import Path

import numpy as np

try:
    from PIL import ImageFile

    # Memotion trae algunos JPEG truncados: se cargan igual en vez de fallar.
    ImageFile.LOAD_TRUNCATED_IMAGES = True
except ImportError:
    pass

RAIZ = Path(os.environ.get("PROYECTO2_RAIZ", "/content/drive/MyDrive/AI/Proyecto 2"))
DATOS = RAIZ / "datos"
CACHE = RAIZ / "cache"
EVIDENCIAS = RAIZ / "evidencias"
MODELOS = RAIZ / "modelos"
MUESTRA = RAIZ / "muestra"
RUTA_SPLITS = RAIZ / "splits.csv"

SEMILLA = 42
CLASES = ("ofensivo", "sarcastico", "positivo")
DIM_IMG = 2048
DIM_TXT = 768
DIM_ENTRADA = DIM_IMG + DIM_TXT + 1
TOKEN_SIN_TEXTO = "[SIN_TEXTO]"
MIN_CARACTERES_TEXTO = 3
UMBRAL_PHASH = 4
PROPORCIONES = {"train": 0.70, "val": 0.15, "test": 0.15}


def fijar_semilla(semilla: int = SEMILLA) -> None:
    """Fija la semilla de random, numpy y torch (si esta instalado)."""
    random.seed(semilla)
    np.random.seed(semilla)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def cache_valida(ruta: Path, forma: tuple[int, int]) -> bool:
    """True si el .npy existe, se puede leer y tiene la forma esperada (no truncado)."""
    if not ruta.exists():
        return False
    try:
        return np.load(ruta, mmap_mode="r").shape == forma
    except (ValueError, OSError):
        return False


def crear_carpetas() -> None:
    """Crea las carpetas de trabajo bajo RAIZ si no existen."""
    for carpeta in (DATOS, CACHE, EVIDENCIAS, MODELOS, MUESTRA):
        carpeta.mkdir(parents=True, exist_ok=True)
