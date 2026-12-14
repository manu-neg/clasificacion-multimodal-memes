"""Metricas comunes, predicciones, matrices de confusion y muestra final (C2)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from config import CLASES, EVIDENCIAS, MUESTRA, SEMILLA

ETIQUETAS = list(range(len(CLASES)))
NOMBRES_CLASES = ("Ofensivo", "Sarcastico", "Positivo")
COLUMNAS_PROBAS = ["p_of", "p_sa", "p_po"]


def normalizar_filas(matriz: np.ndarray) -> np.ndarray:
    """Divide cada fila por su suma (las filas vacias quedan en cero)."""
    matriz = np.asarray(matriz, dtype=np.float64)
    sumas = matriz.sum(axis=1, keepdims=True)
    return np.divide(matriz, sumas, out=np.zeros_like(matriz), where=sumas > 0)


def _f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 macro; una prediccion -1 no pertenece a ninguna clase y cuenta como error."""
    return float(f1_score(y_true, y_pred, labels=ETIQUETAS, average="macro", zero_division=0))


def _auc(y_true: np.ndarray, probas: np.ndarray) -> float:
    """AUC OvR macro sobre las tres clases."""
    return float(
        roc_auc_score(y_true, probas, multi_class="ovr", average="macro", labels=ETIQUETAS)
    )


def _intervalo(valores: list[float]) -> list[float | None]:
    """Percentiles 2.5 y 97.5 de las remuestras; [None, None] si no hay ninguna."""
    if not valores:
        return [None, None]
    return [float(v) for v in np.percentile(valores, [2.5, 97.5])]


def calcular_metricas(
    y_true, y_pred, probas, modelo: str, n_boot: int = 1000, semilla: int = SEMILLA
) -> dict:
    """Metricas de clasificacion: accuracy, F1, AUC, matriz (misma funcion para MLP y VLM)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    probas = np.asarray(probas, dtype=np.float64)
    n = len(y_true)

    f1_clases = f1_score(y_true, y_pred, labels=ETIQUETAS, average=None, zero_division=0)
    validas = y_pred >= 0
    matriz = confusion_matrix(y_true[validas], y_pred[validas], labels=ETIQUETAS)
    invalidas = int((~validas).sum())

    rng = np.random.default_rng(semilla)
    f1_boot = []
    auc_boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        f1_boot.append(_f1_macro(y_true[idx], y_pred[idx]))
        if len(np.unique(y_true[idx])) == len(CLASES):
            auc_boot.append(_auc(y_true[idx], probas[idx]))

    return {
        "modelo": modelo,
        "n": int(n),
        "accuracy": float((y_true == y_pred).mean()),
        "f1_macro": _f1_macro(y_true, y_pred),
        "f1_macro_ic95": _intervalo(f1_boot),
        "f1_por_clase": {c: float(v) for c, v in zip(CLASES, f1_clases, strict=True)},
        "auc_ovr_macro": _auc(y_true, probas),
        "auc_ovr_macro_ic95": _intervalo(auc_boot),
        "matriz_confusion": matriz.tolist(),
        "matriz_normalizada": normalizar_filas(matriz).tolist(),
        "invalidas": invalidas,
        "invalidas_pct": float(invalidas / n * 100),
    }


def guardar_predicciones(
    ids, y_true, y_pred, probas, ruta: Path, extra: dict | None = None
) -> pd.DataFrame:
    """Escribe pred_*.csv con id, y_true, y_pred, p_of, p_sa, p_po (+ extra)."""
    probas = np.asarray(probas)
    tabla = pd.DataFrame({"id": list(ids), "y_true": y_true, "y_pred": y_pred})
    for k, columna in enumerate(COLUMNAS_PROBAS):
        tabla[columna] = probas[:, k]
    for nombre, valores in (extra or {}).items():
        tabla[nombre] = list(valores)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(ruta, index=False)
    return tabla


def graficar_matrices(m_mlp: np.ndarray, m_vlm: np.ndarray, ruta: Path) -> None:
    """Dos matrices normalizadas lado a lado con escala 0..1."""
    fig, ejes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    imagen = None
    for eje, matriz, titulo in ((ejes[0], m_mlp, "MLP"), (ejes[1], m_vlm, "VLM zero-shot")):
        norm = normalizar_filas(matriz)
        imagen = eje.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        eje.set_xticks(ETIQUETAS, NOMBRES_CLASES)
        eje.set_yticks(ETIQUETAS, NOMBRES_CLASES)
        eje.set_xlabel("Prediccion")
        eje.set_title(titulo)
        for i in ETIQUETAS:
            for j in ETIQUETAS:
                color = "white" if norm[i, j] > 0.5 else "black"
                eje.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", color=color)
    ejes[0].set_ylabel("Clase real")
    fig.colorbar(imagen, ax=ejes.tolist(), label="Proporcion por fila")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Prueba de McNemar exacta entre dos modelos (b: solo A acierta, c: solo B acierta)."""
    y_true = np.asarray(y_true)
    acierta_a = np.asarray(pred_a) == y_true
    acierta_b = np.asarray(pred_b) == y_true
    b = int((acierta_a & ~acierta_b).sum())
    c = int((~acierta_a & acierta_b).sum())
    p_valor = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"b": b, "c": c, "p_valor": p_valor}


def completar_muestra(destino: Path = MUESTRA, evidencias: Path = EVIDENCIAS) -> pd.DataFrame:
    """Agrega pred_mlp, pred_vlm y respuesta_cruda_vlm a muestra.csv."""
    ruta = destino / "muestra.csv"
    muestra = pd.read_csv(ruta)
    muestra = muestra.drop(
        columns=["pred_mlp", "pred_vlm", "respuesta_cruda_vlm"], errors="ignore"
    )
    mlp = pd.read_csv(evidencias / "pred_mlp.csv").rename(columns={"y_pred": "pred_mlp"})
    vlm = pd.read_csv(evidencias / "pred_vlm.csv").rename(
        columns={"y_pred": "pred_vlm", "respuesta_cruda": "respuesta_cruda_vlm"}
    )
    muestra = muestra.merge(mlp[["id", "pred_mlp"]], on="id", how="left")
    muestra = muestra.merge(vlm[["id", "pred_vlm", "respuesta_cruda_vlm"]], on="id", how="left")
    muestra.to_csv(ruta, index=False)
    return muestra
