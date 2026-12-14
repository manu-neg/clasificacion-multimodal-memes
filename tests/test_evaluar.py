"""Pruebas de evaluar.py con datos sinteticos."""

import numpy as np
import pandas as pd
import pytest

import evaluar


def _probas_one_hot(y):
    probas = np.full((len(y), 3), 0.05)
    for fila, clase in enumerate(y):
        probas[fila, clase] = 0.9
    return probas


def test_prediccion_perfecta():
    y = np.array([0, 1, 2] * 10)
    m = evaluar.calcular_metricas(y, y, _probas_one_hot(y), "mlp", n_boot=50)
    assert m["modelo"] == "mlp"
    assert m["n"] == 30
    assert m["accuracy"] == 1.0
    assert m["f1_macro"] == 1.0
    assert m["f1_por_clase"] == {"ofensivo": 1.0, "sarcastico": 1.0, "positivo": 1.0}
    assert m["auc_ovr_macro"] == 1.0
    assert m["f1_macro_ic95"] == [1.0, 1.0]
    assert m["matriz_confusion"] == [[10, 0, 0], [0, 10, 0], [0, 0, 10]]
    assert m["invalidas"] == 0
    assert m["invalidas_pct"] == 0.0


def test_invalidas_cuentan_como_error():
    y = np.array([0, 1, 2] * 10)
    y_pred = y.copy()
    y_pred[:3] = -1
    m = evaluar.calcular_metricas(y, y_pred, _probas_one_hot(y), "vlm", n_boot=50)
    assert m["invalidas"] == 3
    assert m["invalidas_pct"] == pytest.approx(10.0)
    assert m["accuracy"] == pytest.approx(27 / 30)
    assert m["f1_macro"] < 1.0
    assert np.sum(m["matriz_confusion"]) == 27
    assert m["auc_ovr_macro"] == 1.0


def test_caso_conocido_f1_y_matriz():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    probas = _probas_one_hot(y_pred)
    m = evaluar.calcular_metricas(y_true, y_pred, probas, "mlp", n_boot=20)
    assert m["matriz_confusion"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert m["f1_por_clase"]["ofensivo"] == pytest.approx(0.5)
    assert m["f1_por_clase"]["sarcastico"] == pytest.approx(0.8)
    assert m["f1_por_clase"]["positivo"] == pytest.approx(2 / 3)
    assert m["f1_macro"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
    assert m["accuracy"] == pytest.approx(4 / 6)


def test_bootstrap_es_reproducible_y_contiene_la_estimacion():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 3, 90)
    y_pred = np.where(rng.random(90) < 0.7, y_true, rng.integers(0, 3, 90))
    probas = rng.dirichlet(np.ones(3), size=90)
    a = evaluar.calcular_metricas(y_true, y_pred, probas, "mlp", n_boot=100, semilla=1)
    b = evaluar.calcular_metricas(y_true, y_pred, probas, "mlp", n_boot=100, semilla=1)
    assert a == b
    bajo, alto = a["f1_macro_ic95"]
    assert bajo <= a["f1_macro"] <= alto


def test_normalizar_filas():
    matriz = np.array([[2, 2, 0], [0, 0, 0], [1, 0, 3]])
    norm = evaluar.normalizar_filas(matriz)
    assert norm[0].tolist() == [0.5, 0.5, 0.0]
    assert norm[1].tolist() == [0.0, 0.0, 0.0]
    assert norm[2].tolist() == [0.25, 0.0, 0.75]


def test_metricas_incluyen_matriz_normalizada():
    y_true = np.array([0, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 2])
    m = evaluar.calcular_metricas(y_true, y_pred, _probas_one_hot(y_pred), "mlp", n_boot=0)
    assert m["matriz_normalizada"][0] == [0.5, 0.5, 0.0]


def test_ic_vacio_si_ninguna_remuestra_tiene_las_tres_clases():
    y_true = np.array([0, 1, 2])
    m = evaluar.calcular_metricas(y_true, y_true, _probas_one_hot(y_true), "mlp", n_boot=0)
    assert m["f1_macro_ic95"] == [None, None]
    assert m["auc_ovr_macro_ic95"] == [None, None]
    assert m["auc_ovr_macro"] == 1.0


def test_guardar_predicciones(tmp_path):
    y = np.array([0, 2])
    ruta = tmp_path / "sub" / "pred.csv"
    tabla = evaluar.guardar_predicciones(
        ["a", "b"], y, np.array([0, -1]), _probas_one_hot(y), ruta, extra={"valida": [1, 0]}
    )
    leida = pd.read_csv(ruta)
    assert list(leida.columns) == ["id", "y_true", "y_pred", "p_of", "p_sa", "p_po", "valida"]
    assert leida["y_pred"].tolist() == [0, -1]
    assert len(tabla) == 2


def test_graficar_matrices_escribe_png(tmp_path):
    matriz = np.array([[3, 1, 0], [0, 0, 0], [1, 1, 2]])
    ruta = tmp_path / "matrices.png"
    evaluar.graficar_matrices(matriz, matriz, ruta)
    assert ruta.stat().st_size > 0


def test_mcnemar():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    a = np.array([0, 0, 0, 0, 1, 1, 0, 0])
    b = np.array([1, 1, 0, 0, 1, 1, 1, 1])
    r = evaluar.mcnemar(y, a, b)
    assert (r["b"], r["c"]) == (2, 2)
    assert r["p_valor"] == pytest.approx(1.0)


def test_mcnemar_sin_discordancias():
    y = np.array([0, 1])
    assert evaluar.mcnemar(y, y, y)["p_valor"] == 1.0


def test_completar_muestra(tmp_path):
    destino = tmp_path / "muestra"
    destino.mkdir()
    evidencias = tmp_path / "evidencias"
    evidencias.mkdir()
    pd.DataFrame({"id": ["a", "b"], "clase": [0, 1]}).to_csv(destino / "muestra.csv", index=False)
    pd.DataFrame({"id": ["b", "a"], "y_pred": [1, 2]}).to_csv(
        evidencias / "pred_mlp.csv", index=False
    )
    pd.DataFrame(
        {"id": ["a", "b"], "y_pred": [0, -1], "respuesta_cruda": ["Ofensivo", "hola"]}
    ).to_csv(evidencias / "pred_vlm.csv", index=False)
    muestra = evaluar.completar_muestra(destino, evidencias)
    assert muestra["pred_mlp"].tolist() == [2, 1]
    assert muestra["pred_vlm"].tolist() == [0, -1]
    assert muestra["respuesta_cruda_vlm"].tolist() == ["Ofensivo", "hola"]
    releida = pd.read_csv(destino / "muestra.csv")
    assert list(releida.columns) == [
        "id",
        "clase",
        "pred_mlp",
        "pred_vlm",
        "respuesta_cruda_vlm",
    ]
    again = evaluar.completar_muestra(destino, evidencias)
    assert list(again.columns) == list(releida.columns)
