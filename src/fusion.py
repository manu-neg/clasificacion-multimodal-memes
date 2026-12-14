"""Vector de fusion, escalador JSON y MLP de fusion (C2)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from torch import nn

from config import CACHE, CLASES, DIM_ENTRADA

PISO_DESVIACION = 1e-6


def construir_entrada(img: np.ndarray, txt: np.ndarray, sin_texto: np.ndarray) -> np.ndarray:
    """Concatena img | txt | bandera -> (N, 2817)."""
    bandera = np.asarray(sin_texto, dtype=np.float32).reshape(-1, 1)
    return np.hstack([img, txt, bandera]).astype(np.float32)


def ajustar_escalador(X_train: np.ndarray) -> dict:
    """Media y desviacion por columna, solo con train (desv con piso 1e-6)."""
    media = X_train.mean(axis=0, dtype=np.float64)
    desv = np.maximum(X_train.std(axis=0, dtype=np.float64), PISO_DESVIACION)
    return {"media": media.tolist(), "desv": desv.tolist()}


def aplicar_escalador(X: np.ndarray, escalador: dict) -> np.ndarray:
    """Estandariza X con el escalador de train."""
    media = np.asarray(escalador["media"], dtype=np.float32)
    desv = np.asarray(escalador["desv"], dtype=np.float32)
    return ((X - media) / desv).astype(np.float32)


def guardar_escalador(escalador: dict, ruta: Path) -> None:
    """Guarda el escalador en JSON."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(escalador), encoding="utf-8")


def cargar_escalador(ruta: Path) -> dict:
    """Lee el escalador desde JSON."""
    return json.loads(ruta.read_text(encoding="utf-8"))


def cargar_particion(
    particion: str, splits: pd.DataFrame, ocr: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Arma (X sin escalar, y) de una particion desde la cache."""
    sub = splits[splits["particion"] == particion]
    img = np.load(CACHE / f"img_{particion}.npy")
    txt = np.load(CACHE / f"txt_{particion}.npy")
    if len(img) != len(sub) or len(txt) != len(sub):
        raise ValueError(f"La cache de {particion} no coincide con splits.csv")
    sin_texto = ocr.set_index("id").loc[sub["id"], "sin_texto"].to_numpy()
    y = sub["clase"].to_numpy(dtype=np.int64)
    return construir_entrada(img, txt, sin_texto), y


class MLPFusion(nn.Module):
    """2817 -> 512 -> 128 -> 3 con BatchNorm, ReLU y Dropout 0.5/0.3."""

    def __init__(self) -> None:
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(DIM_ENTRADA, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, len(CLASES)),
        )

    def forward(self, x):
        """Devuelve logits (N, 3)."""
        return self.red(x)
