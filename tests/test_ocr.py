"""Pruebas de ocr.py: limpieza, CER y reanudacion del cache con un lector falso."""

import pandas as pd
import pytest

import ocr
from config import TOKEN_SIN_TEXTO


def test_limpiar_texto_colapsa_espacios_y_control():
    assert ocr.limpiar_texto("  hola \n\t  mundo\x00!  ") == "hola mundo !"
    assert ocr.limpiar_texto("") == ""
    assert ocr.limpiar_texto(None) == ""


def test_es_sin_texto():
    assert ocr.es_sin_texto("")
    assert ocr.es_sin_texto("  ?! .. ")
    assert ocr.es_sin_texto("ab")
    assert not ocr.es_sin_texto("abc")
    assert not ocr.es_sin_texto("a b c")
    assert ocr.es_sin_texto("a b c", minimo=4)


def test_cer_casos_conocidos():
    assert ocr.cer("abc", "abc") == 0.0
    assert ocr.cer("abd", "abc") == pytest.approx(1 / 3)
    assert ocr.cer("", "abc") == 1.0
    assert ocr.cer("ab", "abcd") == pytest.approx(0.5)
    assert ocr.cer("kitten", "sitting") == pytest.approx(3 / 7)


def test_cer_referencia_vacia():
    assert ocr.cer("", "") == 0.0
    assert ocr.cer("algo", "") == 1.0


def test_evaluar_cer_esquema_y_valores():
    tabla = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "texto_ocr": ["hola", "HOLA", TOKEN_SIN_TEXTO],
            "sin_texto": [0, 0, 1],
        }
    )
    memotion = pd.DataFrame({"id": ["a", "b", "c"], "text_corrected": ["hola", "hola", "hola"]})
    resultado = ocr.evaluar_cer(tabla, memotion)
    assert set(resultado) == {"cer_medio", "cer_mediana", "n", "pct_sin_texto"}
    assert resultado["n"] == 3
    assert resultado["cer_medio"] == pytest.approx(1 / 3)
    assert resultado["cer_mediana"] == 0.0
    assert resultado["pct_sin_texto"] == pytest.approx(100 / 3)


class LectorFalso:
    """Lector OCR de prueba que cuenta las imagenes leidas."""

    def __init__(self, textos):
        self.textos = textos
        self.leidas = []

    def readtext(self, ruta, detail=0):
        self.leidas.append(ruta)
        return self.textos[ruta.rsplit("/", 1)[-1]]


def _splits(n):
    return pd.DataFrame(
        {"id": [f"i{k}" for k in range(n)], "ruta_imagen": [f"i{k}.jpg" for k in range(n)]}
    )


def test_extraer_ocr_limpia_y_marca_sin_texto(tmp_path, monkeypatch):
    lector = LectorFalso({"i0.jpg": ["Hola", "  mundo "], "i1.jpg": ["?"]})
    monkeypatch.setattr(ocr, "_crear_lector", lambda: lector)
    monkeypatch.setattr(ocr, "_leer_imagen", lambda ruta: str(ruta))
    resultado = ocr.extraer_ocr(_splits(2), ruta_salida=tmp_path / "ocr.csv")
    assert list(resultado["texto_ocr"]) == ["Hola mundo", TOKEN_SIN_TEXTO]
    assert list(resultado["sin_texto"]) == [0, 1]


def test_extraer_ocr_reanuda_sin_repetir(tmp_path, monkeypatch):
    salida = tmp_path / "ocr.csv"
    monkeypatch.setattr(ocr, "_leer_imagen", lambda ruta: str(ruta))
    textos = {f"i{k}.jpg": [f"palabra{k}"] for k in range(4)}
    primero = LectorFalso(textos)
    monkeypatch.setattr(ocr, "_crear_lector", lambda: primero)
    ocr.extraer_ocr(_splits(2), ruta_salida=salida, guardar_cada=1)
    assert len(primero.leidas) == 2

    segundo = LectorFalso(textos)
    monkeypatch.setattr(ocr, "_crear_lector", lambda: segundo)
    resultado = ocr.extraer_ocr(_splits(4), ruta_salida=salida)
    assert [r.rsplit("/", 1)[-1] for r in segundo.leidas] == ["i2.jpg", "i3.jpg"]
    assert list(resultado["id"]) == ["i0", "i1", "i2", "i3"]
    assert resultado["texto_ocr"][3] == "palabra3"


def test_leer_imagen_gif_animado_png_rgba_e_ilegible(tmp_path):
    from PIL import Image

    gif = tmp_path / "animado.jpg"
    cuadros = [Image.new("RGB", (40, 30), (i * 80, 0, 0)) for i in range(3)]
    cuadros[0].save(gif, format="GIF", save_all=True, append_images=cuadros[1:])
    assert ocr._leer_imagen(gif).shape == (30, 40, 3)

    png = tmp_path / "rgba.png"
    Image.new("RGBA", (20, 10), (0, 0, 0, 0)).save(png)
    assert ocr._leer_imagen(png).shape == (10, 20, 3)

    basura = tmp_path / "basura.jpg"
    basura.write_bytes(b"no es imagen")
    assert ocr._leer_imagen(basura) is None


def test_extraer_ocr_imagen_ilegible_queda_sin_texto(tmp_path, monkeypatch):
    lector = LectorFalso({})
    monkeypatch.setattr(ocr, "_crear_lector", lambda: lector)
    monkeypatch.setattr(ocr, "_leer_imagen", lambda ruta: None)
    resultado = ocr.extraer_ocr(_splits(1), ruta_salida=tmp_path / "ocr.csv")
    assert list(resultado["sin_texto"]) == [1]
    assert lector.leidas == []
