"""Extraccion de embeddings de imagen con ResNet50 congelada (C1)."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from config import CACHE, DIM_IMG, RAIZ, cache_valida


def crear_resnet(dispositivo: str):
    """ResNet50 IMAGENET1K_V2 con fc = Identity, congelada y en eval()."""
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    modelo = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    modelo.fc = torch.nn.Identity()
    modelo.eval()
    for parametro in modelo.parameters():
        parametro.requires_grad = False
    return modelo.to(dispositivo)


def transformacion() -> Callable:
    """Transformacion de entrada de los pesos de ResNet50."""
    from torchvision.models import ResNet50_Weights

    return ResNet50_Weights.IMAGENET1K_V2.transforms()


def extraer_imagenes(modelo, rutas: list[Path], dispositivo: str, lote: int = 32) -> np.ndarray:
    """Devuelve embeddings float32 de forma (N, 2048)."""
    import torch
    from PIL import Image

    transformar = transformacion()
    bloques = []
    with torch.no_grad():
        for inicio in range(0, len(rutas), lote):
            tensores = []
            for ruta in rutas[inicio : inicio + lote]:
                with Image.open(ruta) as imagen:
                    tensores.append(transformar(imagen.convert("RGB")))
            salida = modelo(torch.stack(tensores).to(dispositivo))
            bloques.append(salida.cpu().numpy().astype(np.float32))
    if not bloques:
        return np.zeros((0, DIM_IMG), dtype=np.float32)
    return np.concatenate(bloques)


def cachear_imagenes(splits: pd.DataFrame, particion: str, dispositivo: str) -> Path:
    """Escribe cache/img_{particion}.npy si no existe con la forma correcta."""
    ruta = CACHE / f"img_{particion}.npy"
    filas = splits[splits["particion"] == particion]
    if cache_valida(ruta, (len(filas), DIM_IMG)):
        return ruta
    rutas = [RAIZ / r for r in filas["ruta_imagen"]]
    embeddings = extraer_imagenes(crear_resnet(dispositivo), rutas, dispositivo)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.save(ruta, embeddings)
    return ruta
