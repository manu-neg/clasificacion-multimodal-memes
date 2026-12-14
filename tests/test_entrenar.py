"""Pruebas de entrenar.py con datos sinteticos."""

import numpy as np
import pytest

import entrenar
from config import DIM_ENTRADA, fijar_semilla
from fusion import MLPFusion


def _datos(n: int, semilla: int):
    rng = np.random.default_rng(semilla)
    X = rng.normal(size=(n, DIM_ENTRADA)).astype(np.float32)
    y = rng.integers(0, 3, size=n)
    return X, y


def test_pesos_clase_inverso_y_normalizado():
    y = np.array([0] * 6 + [1] * 3 + [2] * 1)
    pesos = entrenar.pesos_clase(y)
    assert pesos.shape == (3,)
    assert pesos[0] < pesos[1] < pesos[2]
    assert pesos.sum().item() == pytest.approx(3.0, rel=1e-5)
    assert (pesos[2] / pesos[0]).item() == pytest.approx(6.0, rel=1e-4)


def test_entrenamiento_corto_devuelve_esquema_de_curvas():
    fijar_semilla()
    X_train, y_train = _datos(96, 0)
    X_val, y_val = _datos(48, 1)
    curvas = entrenar.entrenar(
        MLPFusion(), X_train, y_train, X_val, y_val, epocas=3, paciencia=5, lote=32
    )
    claves = {"epoca", "perdida_train", "perdida_val", "f1_train", "f1_val", "mejor_epoca"}
    assert set(curvas) == claves
    assert curvas["epoca"] == [1, 2, 3]
    for clave in ("perdida_train", "perdida_val", "f1_train", "f1_val"):
        assert len(curvas[clave]) == 3
    assert curvas["mejor_epoca"] in curvas["epoca"]


def test_early_stopping_corta_antes_de_las_epocas():
    fijar_semilla()
    X_train, y_train = _datos(64, 2)
    X_val, y_val = _datos(32, 3)
    curvas = entrenar.entrenar(
        MLPFusion(), X_train, y_train, X_val, y_val, epocas=30, paciencia=1, lote=32
    )
    assert len(curvas["epoca"]) < 30


def test_restaura_el_mejor_estado():
    fijar_semilla()
    X_train, y_train = _datos(64, 4)
    X_val, y_val = _datos(32, 5)
    modelo = MLPFusion()
    curvas = entrenar.entrenar(modelo, X_train, y_train, X_val, y_val, epocas=4, lote=32)
    probas = entrenar.predecir_probas(modelo, X_val)
    f1_restaurado = entrenar._f1_macro(y_val, probas.argmax(axis=1))
    assert f1_restaurado == pytest.approx(max(curvas["f1_val"]), abs=1e-9)


def test_predecir_probas_forma_y_suma():
    X, _ = _datos(10, 6)
    probas = entrenar.predecir_probas(MLPFusion(), X)
    assert probas.shape == (10, 3)
    assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-5)


def test_predecir_probas_deja_el_modelo_en_eval():
    modelo = MLPFusion()
    entrenar.predecir_probas(modelo, _datos(4, 7)[0])
    assert not modelo.training


def test_graficar_curvas_escribe_png(tmp_path):
    curvas = {
        "epoca": [1, 2],
        "perdida_train": [1.0, 0.8],
        "perdida_val": [1.1, 0.9],
        "f1_train": [0.3, 0.5],
        "f1_val": [0.3, 0.4],
        "mejor_epoca": 2,
    }
    ruta = tmp_path / "salida" / "curvas.png"
    entrenar.graficar_curvas(curvas, ruta)
    assert ruta.stat().st_size > 0
