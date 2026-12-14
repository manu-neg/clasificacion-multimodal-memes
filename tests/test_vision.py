"""Pruebas de vision.py con imagenes sinteticas y un modelo falso."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402

import vision  # noqa: E402
from config import DIM_IMG  # noqa: E402


class ModeloFalso:
    """Reduce cada imagen a (2048,) con su media espacial por canal."""

    def __call__(self, lote):
        medias = lote.mean(dim=(2, 3))
        return medias.repeat(1, DIM_IMG // 3 + 1)[:, :DIM_IMG]


def _crear_imagenes(carpeta, n):
    rutas = []
    for k in range(n):
        ruta = carpeta / f"img_{k}.jpg"
        Image.new("RGB", (40 + k, 30), (20 * k, 50, 90)).save(ruta)
        rutas.append(ruta)
    return rutas


def test_extraer_imagenes_forma_y_tipo(tmp_path):
    rutas = _crear_imagenes(tmp_path, 3)
    salida = vision.extraer_imagenes(ModeloFalso(), rutas, "cpu", lote=2)
    assert salida.shape == (3, DIM_IMG)
    assert salida.dtype == np.float32


def test_extraer_imagenes_lista_vacia():
    assert vision.extraer_imagenes(ModeloFalso(), [], "cpu").shape == (0, DIM_IMG)


def test_cachear_imagenes_reutiliza_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(vision, "RAIZ", tmp_path)
    _crear_imagenes(tmp_path, 3)
    llamadas = []

    def falso(dispositivo):
        llamadas.append(dispositivo)
        return ModeloFalso()

    monkeypatch.setattr(vision, "crear_resnet", falso)
    splits = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "ruta_imagen": ["img_0.jpg", "img_1.jpg", "img_2.jpg"],
            "particion": ["train", "test", "train"],
        }
    )
    ruta = vision.cachear_imagenes(splits, "train", "cpu")
    assert ruta == tmp_path / "cache" / "img_train.npy"
    assert np.load(ruta).shape == (2, DIM_IMG)
    vision.cachear_imagenes(splits, "train", "cpu")
    assert len(llamadas) == 1

    ruta.write_bytes(ruta.read_bytes()[:200])
    vision.cachear_imagenes(splits, "train", "cpu")
    assert len(llamadas) == 2
    assert np.load(ruta).shape == (2, DIM_IMG)
