"""Pruebas de fusion.py con datos sinteticos."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import fusion
from config import DIM_ENTRADA, DIM_IMG, DIM_TXT


def test_construir_entrada_forma_y_orden():
    img = np.ones((4, DIM_IMG), dtype=np.float32)
    txt = np.full((4, DIM_TXT), 2.0, dtype=np.float32)
    X = fusion.construir_entrada(img, txt, np.array([0, 1, 0, 1]))
    assert X.shape == (4, DIM_ENTRADA)
    assert X.dtype == np.float32
    assert X[0, 0] == 1.0
    assert X[0, DIM_IMG] == 2.0
    assert X[:, -1].tolist() == [0.0, 1.0, 0.0, 1.0]


def test_escalador_usa_solo_estadisticas_de_train():
    rng = np.random.default_rng(0)
    X_train = rng.normal(5.0, 2.0, size=(200, 3)).astype(np.float32)
    X_val = rng.normal(100.0, 50.0, size=(50, 3)).astype(np.float32)
    escalador = fusion.ajustar_escalador(X_train)
    assert np.allclose(escalador["media"], X_train.mean(axis=0), atol=1e-5)
    Z_train = fusion.aplicar_escalador(X_train, escalador)
    Z_val = fusion.aplicar_escalador(X_val, escalador)
    assert np.allclose(Z_train.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(Z_train.std(axis=0), 1.0, atol=1e-4)
    assert Z_val.mean() > 10.0


def test_escalador_piso_de_desviacion():
    X = np.ones((10, 2), dtype=np.float32)
    escalador = fusion.ajustar_escalador(X)
    assert min(escalador["desv"]) >= 1e-6
    assert np.isfinite(fusion.aplicar_escalador(X, escalador)).all()


def test_escalador_ida_y_vuelta_json(tmp_path):
    escalador = fusion.ajustar_escalador(np.arange(12, dtype=np.float32).reshape(4, 3))
    ruta = tmp_path / "escalador.json"
    fusion.guardar_escalador(escalador, ruta)
    leido = fusion.cargar_escalador(ruta)
    assert np.allclose(leido["media"], escalador["media"])
    assert np.allclose(leido["desv"], escalador["desv"])


def test_mlp_salida_y_entrada():
    modelo = fusion.MLPFusion().eval()
    salida = modelo(torch.randn(5, DIM_ENTRADA))
    assert salida.shape == (5, 3)
    assert modelo.red[0].in_features == 2817


def test_mlp_capas():
    capas = list(fusion.MLPFusion().red)
    tipos = [type(c) for c in capas]
    assert tipos == [
        nn.Linear,
        nn.BatchNorm1d,
        nn.ReLU,
        nn.Dropout,
        nn.Linear,
        nn.BatchNorm1d,
        nn.ReLU,
        nn.Dropout,
        nn.Linear,
    ]
    assert capas[3].p == 0.5
    assert capas[7].p == 0.3
    assert (capas[0].out_features, capas[4].out_features, capas[8].out_features) == (512, 128, 3)


def test_cargar_particion(tmp_path, monkeypatch):
    monkeypatch.setattr(fusion, "CACHE", tmp_path)
    np.save(tmp_path / "img_val.npy", np.zeros((2, DIM_IMG), dtype=np.float32))
    np.save(tmp_path / "txt_val.npy", np.zeros((2, DIM_TXT), dtype=np.float32))
    splits = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "clase": [0, 2, 1],
            "particion": ["train", "val", "val"],
        }
    )
    ocr = pd.DataFrame({"id": ["c", "b", "a"], "sin_texto": [1, 0, 0]})
    X, y = fusion.cargar_particion("val", splits, ocr)
    assert X.shape == (2, DIM_ENTRADA)
    assert y.tolist() == [2, 1]
    assert X[:, -1].tolist() == [0.0, 1.0]


def test_cargar_particion_cache_inconsistente(tmp_path, monkeypatch):
    monkeypatch.setattr(fusion, "CACHE", tmp_path)
    np.save(tmp_path / "img_val.npy", np.zeros((1, DIM_IMG), dtype=np.float32))
    np.save(tmp_path / "txt_val.npy", np.zeros((1, DIM_TXT), dtype=np.float32))
    splits = pd.DataFrame({"id": ["a", "b"], "clase": [0, 1], "particion": ["val", "val"]})
    ocr = pd.DataFrame({"id": ["a", "b"], "sin_texto": [0, 0]})
    with pytest.raises(ValueError):
        fusion.cargar_particion("val", splits, ocr)
