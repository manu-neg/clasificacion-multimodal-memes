"""Pruebas de src/vlm.py sin red ni modelo."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import vlm  # noqa: E402


def test_normalizar_quita_tildes_mayusculas_y_signos():
    assert vlm.normalizar("  SARC" + chr(0xC1) + "STICO!! ") == "sarcastico"
    assert vlm.normalizar("Ofensivo.") == "ofensivo"


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ("Ofensivo", 0),
        ("sarc" + chr(0xE1) + "stico", 1),
        ("POSITIVO.", 2),
        ("La respuesta es: Sarcastico", 1),
        ("**Positivo**", 2),
        ("Positivo, no ofensivo", 2),
        ("no lo se", None),
        ("", None),
    ],
)
def test_parsear_respuesta(texto, esperado):
    assert vlm.parsear_respuesta(texto) == esperado


def test_probas_desde_logits_suma_uno_y_argmax():
    logits = torch.zeros(1, 20)
    logits[0, 7] = 1.0
    logits[0, 3] = 5.0
    logits[0, 11] = 2.0
    probas = vlm.probas_desde_logits(logits, [7, 3, 11])
    assert probas.shape == (3,)
    assert probas.sum() == pytest.approx(1.0)
    assert int(np.argmax(probas)) == 1


class _TokenizadorFalso:
    def __init__(self, tabla):
        self.tabla = tabla

    def encode(self, texto, add_special_tokens=False):
        return self.tabla[texto]


def test_ids_primer_token_distintos():
    tabla = {"Ofensivo": [10, 99], "Sarcastico": [20], "Positivo": [30, 1]}
    processor = SimpleNamespace(tokenizer=_TokenizadorFalso(tabla))
    assert vlm.ids_primer_token(processor) == [10, 20, 30]


def test_ids_primer_token_repetidos_falla():
    tabla = {"Ofensivo": [10], "Sarcastico": [10], "Positivo": [30]}
    processor = SimpleNamespace(tokenizer=_TokenizadorFalso(tabla))
    with pytest.raises(AssertionError):
        vlm.ids_primer_token(processor)


def _splits_falso():
    return pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "ruta_imagen": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"],
            "clase": [0, 1, 2, 1],
            "particion": ["test", "test", "test", "val"],
            "grupo_phash": [0, 1, 2, 3],
        }
    )


def test_ejecutar_reanuda_y_filtra_particion(tmp_path, monkeypatch):
    llamadas = []

    def falso(ruta, processor, modelo, prompt=vlm.PROMPT, max_tokens=5):
        llamadas.append(Path(ruta).name)
        return {
            "respuesta_cruda": "Ofensivo",
            "y_pred": 0,
            "p_of": 0.6,
            "p_sa": 0.3,
            "p_po": 0.1,
            "valida": 1,
        }

    monkeypatch.setattr(vlm, "clasificar_imagen", falso)
    salida = tmp_path / "pred.csv"
    previo = pd.DataFrame(
        [
            {
                "id": "a",
                "y_true": 0,
                "y_pred": 0,
                "p_of": 0.5,
                "p_sa": 0.3,
                "p_po": 0.2,
                "respuesta_cruda": "Ofensivo",
                "valida": 1,
            }
        ]
    )
    previo.to_csv(salida, index=False)

    resultado = vlm.ejecutar(_splits_falso(), "test", None, None, salida, guardar_cada=1)

    assert llamadas == ["b.jpg", "c.jpg"]
    assert list(resultado["id"]) == ["a", "b", "c"]
    assert list(resultado.columns) == vlm.COLUMNAS_SALIDA
    assert list(pd.read_csv(salida)["id"]) == ["a", "b", "c"]

    llamadas.clear()
    vlm.ejecutar(_splits_falso(), "test", None, None, salida)
    assert llamadas == []


def test_ejecutar_limite(tmp_path, monkeypatch):
    def falso(ruta, processor, modelo, prompt=vlm.PROMPT, max_tokens=5):
        return {
            "respuesta_cruda": "x",
            "y_pred": -1,
            "p_of": 0.3,
            "p_sa": 0.3,
            "p_po": 0.4,
            "valida": 0,
        }

    monkeypatch.setattr(vlm, "clasificar_imagen", falso)
    resultado = vlm.ejecutar(_splits_falso(), "test", None, None, tmp_path / "p.csv", limite=2)
    assert len(resultado) == 2
    assert (resultado["valida"] == 0).all()


def test_preparar_credenciales_kaggle_token_nuevo(monkeypatch):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_abc123 ")
    vlm.preparar_credenciales_kaggle()
    assert vlm.os.environ["KAGGLE_API_TOKEN"] == "KGAT_abc123"


def test_preparar_credenciales_kaggle_clave_clasica(monkeypatch):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("KAGGLE_KEY", "0123456789abcdef0123456789abcdef")
    vlm.preparar_credenciales_kaggle()
    assert "KAGGLE_API_TOKEN" not in vlm.os.environ


def test_unir_tipos_enteros_en_corrida_nueva():
    previo = pd.DataFrame(columns=vlm.COLUMNAS_SALIDA)
    nuevos = [
        {"id": "a", "y_true": 0, "y_pred": -1, "p_of": 0.2, "p_sa": 0.3, "p_po": 0.5,
         "respuesta_cruda": "", "valida": 0},
    ]
    tabla = vlm._unir(previo, nuevos)
    assert list(tabla.columns) == vlm.COLUMNAS_SALIDA
    for columna in ("y_true", "y_pred", "valida"):
        assert pd.api.types.is_integer_dtype(tabla[columna])
    assert len(vlm._unir(previo, [])) == 0
