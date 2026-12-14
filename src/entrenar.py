"""Entrenamiento del MLP con early stopping por F1 macro de val (C2)."""

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from config import CLASES

ETIQUETAS = list(range(len(CLASES)))
LOTE_INFERENCIA = 1024


def pesos_clase(y_train: np.ndarray) -> torch.Tensor:
    """Pesos inversos a la frecuencia de clase, normalizados, solo con train."""
    conteos = np.bincount(y_train, minlength=len(CLASES)).astype(np.float64)
    inversos = 1.0 / np.maximum(conteos, 1.0)
    pesos = inversos / inversos.sum() * len(CLASES)
    return torch.tensor(pesos, dtype=torch.float32)


def _f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 macro sobre las tres clases."""
    return float(f1_score(y_true, y_pred, labels=ETIQUETAS, average="macro", zero_division=0))


def _evaluar(modelo, X: torch.Tensor, y: torch.Tensor, funcion_perdida) -> tuple[float, float]:
    """Perdida y F1 macro de un conjunto completo en modo evaluacion."""
    modelo.eval()
    with torch.no_grad():
        logits = modelo(X)
        perdida = funcion_perdida(logits, y).item()
    y_pred = logits.argmax(dim=1).cpu().numpy()
    return perdida, _f1_macro(y.cpu().numpy(), y_pred)


def entrenar(
    modelo,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epocas: int = 60,
    paciencia: int = 8,
    lr: float = 1e-3,
    peso_decay: float = 1e-4,
    lote: int = 64,
    dispositivo: str = "cpu",
) -> dict:
    """Entrena con AdamW y devuelve las curvas (esquema curvas_mlp.json)."""
    modelo.to(dispositivo)
    funcion_perdida = nn.CrossEntropyLoss(weight=pesos_clase(y_train).to(dispositivo))
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=peso_decay)
    Xt = torch.from_numpy(X_train).float().to(dispositivo)
    yt = torch.from_numpy(y_train).long().to(dispositivo)
    Xv = torch.from_numpy(X_val).float().to(dispositivo)
    yv = torch.from_numpy(y_val).long().to(dispositivo)

    curvas = {
        "epoca": [],
        "perdida_train": [],
        "perdida_val": [],
        "f1_train": [],
        "f1_val": [],
    }
    mejor_f1 = -1.0
    mejor_epoca = 0
    mejor_estado = copy.deepcopy(modelo.state_dict())
    sin_mejora = 0

    for epoca in range(1, epocas + 1):
        modelo.train()
        orden = torch.randperm(len(Xt), device=dispositivo)
        for inicio in range(0, len(orden), lote):
            idx = orden[inicio : inicio + lote]
            if len(idx) < 2:
                continue
            optimizador.zero_grad()
            funcion_perdida(modelo(Xt[idx]), yt[idx]).backward()
            optimizador.step()
        perdida_train, f1_train = _evaluar(modelo, Xt, yt, funcion_perdida)
        perdida_val, f1_val = _evaluar(modelo, Xv, yv, funcion_perdida)
        curvas["epoca"].append(epoca)
        curvas["perdida_train"].append(perdida_train)
        curvas["perdida_val"].append(perdida_val)
        curvas["f1_train"].append(f1_train)
        curvas["f1_val"].append(f1_val)
        if f1_val > mejor_f1:
            mejor_f1 = f1_val
            mejor_epoca = epoca
            mejor_estado = copy.deepcopy(modelo.state_dict())
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break

    modelo.load_state_dict(mejor_estado)
    curvas["mejor_epoca"] = mejor_epoca
    return curvas


def predecir_probas(modelo, X: np.ndarray, dispositivo: str = "cpu") -> np.ndarray:
    """Probabilidades softmax (N, 3)."""
    modelo.to(dispositivo)
    modelo.eval()
    salidas = []
    with torch.no_grad():
        for inicio in range(0, len(X), LOTE_INFERENCIA):
            lote = torch.from_numpy(X[inicio : inicio + LOTE_INFERENCIA]).float().to(dispositivo)
            salidas.append(torch.softmax(modelo(lote), dim=1).cpu().numpy())
    return np.concatenate(salidas, axis=0)


def graficar_curvas(curvas: dict, ruta: Path) -> None:
    """Figura de perdida y F1 de train y val por epoca."""
    fig, (eje_perdida, eje_f1) = plt.subplots(1, 2, figsize=(10, 4))
    for eje, nombre, titulo in (
        (eje_perdida, "perdida", "Perdida"),
        (eje_f1, "f1", "F1 macro"),
    ):
        eje.plot(curvas["epoca"], curvas[f"{nombre}_train"], label="train")
        eje.plot(curvas["epoca"], curvas[f"{nombre}_val"], label="val")
        eje.axvline(curvas["mejor_epoca"], color="gray", linestyle="--", label="mejor epoca")
        eje.set_xlabel("Epoca")
        eje.set_title(titulo)
        eje.legend()
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
