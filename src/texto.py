"""Embeddings de texto con DistilBERT congelado y mean pooling (C1)."""

from pathlib import Path

import numpy as np
import pandas as pd

from config import CACHE, DIM_TXT, cache_valida


def crear_distilbert(dispositivo: str):
    """Devuelve (tokenizer, modelo) de distilbert-base-uncased congelado."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    modelo = AutoModel.from_pretrained("distilbert-base-uncased")
    modelo.eval()
    for parametro in modelo.parameters():
        parametro.requires_grad = False
    return tokenizer, modelo.to(dispositivo)


def mean_pooling(ultimo_estado, mascara):
    """Promedio de los estados ocultos ponderado por la mascara de atencion."""
    pesos = mascara.unsqueeze(-1).to(ultimo_estado.dtype)
    return (ultimo_estado * pesos).sum(dim=1) / pesos.sum(dim=1).clamp(min=1e-9)


def extraer_textos(
    textos: list[str],
    tokenizer,
    modelo,
    dispositivo: str,
    lote: int = 64,
    max_len: int = 128,
) -> np.ndarray:
    """Devuelve embeddings float32 de forma (N, 768)."""
    import torch

    bloques = []
    with torch.no_grad():
        for inicio in range(0, len(textos), lote):
            codificado = tokenizer(
                list(textos[inicio : inicio + lote]),
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            codificado = {k: v.to(dispositivo) for k, v in codificado.items()}
            estado = modelo(**codificado).last_hidden_state
            vectores = mean_pooling(estado, codificado["attention_mask"])
            bloques.append(vectores.cpu().numpy().astype(np.float32))
    if not bloques:
        return np.zeros((0, DIM_TXT), dtype=np.float32)
    return np.concatenate(bloques)


def cachear_textos(
    splits: pd.DataFrame, ocr: pd.DataFrame, particion: str, dispositivo: str
) -> Path:
    """Escribe cache/txt_{particion}.npy si no existe con la forma correcta."""
    ruta = CACHE / f"txt_{particion}.npy"
    ids = splits.loc[splits["particion"] == particion, "id"]
    if cache_valida(ruta, (len(ids), DIM_TXT)):
        return ruta
    textos = ocr.set_index("id").loc[ids, "texto_ocr"].tolist()
    tokenizer, modelo = crear_distilbert(dispositivo)
    embeddings = extraer_textos(textos, tokenizer, modelo, dispositivo)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.save(ruta, embeddings)
    return ruta
