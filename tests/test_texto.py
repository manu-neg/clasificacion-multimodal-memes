"""Pruebas de texto.py con tensores aleatorios y un modelo falso."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import texto  # noqa: E402
from config import DIM_TXT  # noqa: E402


def test_mean_pooling_ignora_relleno():
    generador = torch.Generator().manual_seed(0)
    estado = torch.randn(2, 5, 8, generator=generador)
    mascara = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    resultado = texto.mean_pooling(estado, mascara)
    assert resultado.shape == (2, 8)
    assert torch.allclose(resultado[0], estado[0, :3].mean(dim=0), atol=1e-6)
    assert torch.allclose(resultado[1], estado[1].mean(dim=0), atol=1e-6)


def test_mean_pooling_mascara_vacia_no_da_nan():
    resultado = texto.mean_pooling(torch.randn(1, 3, 4), torch.zeros(1, 3, dtype=torch.long))
    assert torch.isfinite(resultado).all()


class TokenizadorFalso:
    """Convierte cada texto en ids segun su cantidad de palabras."""

    def __call__(self, textos, padding, truncation, max_length, return_tensors):
        largo = max(len(t.split()) for t in textos)
        ids = torch.zeros(len(textos), largo, dtype=torch.long)
        mascara = torch.zeros(len(textos), largo, dtype=torch.long)
        for fila, t in enumerate(textos):
            n = len(t.split())
            ids[fila, :n] = 1
            mascara[fila, :n] = 1
        return {"input_ids": ids, "attention_mask": mascara}


class SalidaFalsa:
    def __init__(self, estado):
        self.last_hidden_state = estado


class ModeloFalso:
    """Devuelve estados ocultos constantes de dimension 768."""

    def __call__(self, input_ids, attention_mask):
        return SalidaFalsa(torch.ones(*input_ids.shape, DIM_TXT))


def test_extraer_textos_forma_y_tipo():
    textos = ["uno dos", "tres", "cuatro cinco seis"]
    salida = texto.extraer_textos(textos, TokenizadorFalso(), ModeloFalso(), "cpu", lote=2)
    assert salida.shape == (3, DIM_TXT)
    assert salida.dtype == np.float32
    assert np.allclose(salida, 1.0)


def test_extraer_textos_vacio():
    salida = texto.extraer_textos([], TokenizadorFalso(), ModeloFalso(), "cpu")
    assert salida.shape == (0, DIM_TXT)


def test_cachear_textos_reutiliza_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(texto, "CACHE", tmp_path)
    llamadas = []

    def falso(dispositivo):
        llamadas.append(dispositivo)
        return TokenizadorFalso(), ModeloFalso()

    monkeypatch.setattr(texto, "crear_distilbert", falso)
    splits = pd.DataFrame({"id": ["a", "b", "c"], "particion": ["train", "val", "train"]})
    ocr = pd.DataFrame(
        {"id": ["a", "b", "c"], "texto_ocr": ["hola mundo", "[SIN_TEXTO]", "adios"]}
    )
    ruta = texto.cachear_textos(splits, ocr, "train", "cpu")
    assert ruta == tmp_path / "txt_train.npy"
    assert np.load(ruta).shape == (2, DIM_TXT)
    assert len(llamadas) == 1
    texto.cachear_textos(splits, ocr, "train", "cpu")
    assert len(llamadas) == 1
