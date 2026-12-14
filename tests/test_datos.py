"""Pruebas de datos.py: mapeo, agrupado pHash, split y splits persistentes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import datos

FIXTURES = Path(__file__).parent / "fixtures"


def test_cargar_memotion_agrega_id():
    df = datos.cargar_memotion(FIXTURES / "memotion_mini.csv")
    assert list(df["id"]) == ["image_1", "image_2", "image_3", "image_4", "image_5"]
    assert df.loc[3, "text_corrected"] == ""


def test_mapear_ofensivo_tiene_prioridad():
    assert datos.mapear_clase("very_twisted", "very_offensive", "very_positive") == 0
    assert datos.mapear_clase("not_sarcastic", "hateful_offensive", "neutral") == 0


def test_mapear_sarcastico():
    assert datos.mapear_clase("twisted_meaning", "not_offensive", "neutral") == 1
    assert datos.mapear_clase("very_twisted", "not_offensive", "positive") == 1


def test_mapear_positivo():
    assert datos.mapear_clase("not_sarcastic", "not_offensive", "positive") == 2
    assert datos.mapear_clase("not_sarcastic", "not_offensive", "very_positive") == 2


def test_mapear_descarta_otros_casos():
    assert datos.mapear_clase("not_sarcastic", "not_offensive", "neutral") is None
    assert datos.mapear_clase("general", "not_offensive", "positive") is None
    assert datos.mapear_clase("twisted_meaning", "slight", "negative") is None
    assert datos.mapear_clase("not_sarcastic", "slight", "very_positive") is None


def test_mapear_normaliza_mayusculas_y_espacios():
    assert datos.mapear_clase(" Not_Sarcastic ", "NOT_OFFENSIVE", " Positive") == 2
    assert datos.mapear_clase("TWISTED_MEANING", " not_offensive", "neutral") == 1


def test_agrupar_phash_une_transitivamente():
    hashes = [
        "0000000000000000",
        "000000000000000f",  # distancia 4 con el primero
        "00000000000000ff",  # distancia 4 con el segundo, 8 con el primero
        "ffffffffffffffff",
    ]
    grupos = datos.agrupar_phash(hashes, umbral=4)
    assert grupos[0] == grupos[1] == grupos[2]
    assert grupos[3] != grupos[0]


def test_agrupar_phash_umbral_cero_separa_distintos():
    grupos = datos.agrupar_phash(["0000000000000000", "0000000000000001"], umbral=0)
    assert grupos == [0, 1]


def _df_sintetico(n_grupos: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    filas = []
    for grupo in range(n_grupos):
        clase = int(rng.integers(0, 3))
        for k in range(int(rng.integers(1, 4))):
            filas.append({"id": f"g{grupo}_{k}", "clase": clase, "grupo_phash": grupo})
    return pd.DataFrame(filas)


def test_dividir_sin_grupos_compartidos():
    resultado = datos.dividir(_df_sintetico())
    assert resultado.groupby("grupo_phash")["particion"].nunique().max() == 1
    assert set(resultado["particion"]) == {"train", "val", "test"}


def test_dividir_respeta_proporciones_y_estratifica():
    resultado = datos.dividir(_df_sintetico())
    proporciones = resultado["particion"].value_counts(normalize=True)
    assert proporciones["train"] == pytest.approx(0.70, abs=0.05)
    assert proporciones["val"] == pytest.approx(0.15, abs=0.05)
    for clase in range(3):
        sub = resultado[resultado["clase"] == clase]
        assert sub["particion"].value_counts(normalize=True)["test"] == pytest.approx(
            0.15, abs=0.06
        )


def test_dividir_es_determinista():
    df = _df_sintetico()
    assert datos.dividir(df, semilla=1).equals(datos.dividir(df, semilla=1))


def test_crear_o_cargar_splits_nunca_regenera(tmp_path, monkeypatch):
    ruta = tmp_path / "splits.csv"
    esperado = pd.DataFrame(
        {
            "id": ["a"],
            "ruta_imagen": ["datos/a.jpg"],
            "clase": [1],
            "particion": ["val"],
            "grupo_phash": [0],
        }
    )
    esperado.to_csv(ruta, index=False)
    monkeypatch.setattr(datos, "RUTA_SPLITS", ruta)
    leido = datos.crear_o_cargar_splits(tmp_path / "no_existe.csv", tmp_path / "no_existe")
    assert leido.equals(esperado)
    assert ruta.read_text() == esperado.to_csv(index=False)


def test_contar_esquema():
    df = pd.DataFrame(
        {
            "clase": [0, 1, 2, 2],
            "particion": ["train", "train", "val", "test"],
            "grupo_phash": [0, 0, 1, 2],
        }
    )
    conteos = datos.contar(df, antes_mapeo=10)
    assert conteos["antes_mapeo"] == 10
    assert conteos["descartados"] == 6
    assert conteos["duplicados_phash"] == 1
    assert conteos["por_particion"]["train"] == {"ofensivo": 1, "sarcastico": 1, "positivo": 0}
    assert conteos["por_particion"]["test"]["positivo"] == 1


def test_guardar_json_ida_y_vuelta(tmp_path):
    ruta = tmp_path / "sub" / "x.json"
    datos.guardar_json({"a": 1, "b": [1, 2]}, ruta)
    assert json.loads(ruta.read_text(encoding="utf-8")) == {"a": 1, "b": [1, 2]}


def test_copiar_dataset_copia_y_reanuda(tmp_path, monkeypatch):
    raiz = tmp_path / "raiz"
    origen = tmp_path / "origen" / "images"
    origen.mkdir(parents=True)
    (origen / "a.jpg").write_bytes(b"aaaa")
    (origen / "b.JPG").write_bytes(b"bb")
    csv = tmp_path / "origen" / "labels.csv"
    csv.write_text("image_name\na.jpg\n", encoding="utf-8")
    monkeypatch.setattr(datos, "RAIZ", raiz)
    destino = raiz / "datos" / "memotion"
    nuevo_csv, nuevas = datos.copiar_dataset(csv, origen, destino=destino)
    assert nuevo_csv == destino / "labels.csv"
    assert nuevas == destino / "images"
    assert (nuevas / "a.jpg").read_bytes() == b"aaaa"
    assert (nuevas / "b.JPG").exists()
    sello = (nuevas / "a.jpg").stat().st_mtime_ns
    datos.copiar_dataset(csv, origen, destino=destino)
    assert (nuevas / "a.jpg").stat().st_mtime_ns == sello


def test_copiar_dataset_dentro_de_raiz_no_copia(tmp_path, monkeypatch):
    monkeypatch.setattr(datos, "RAIZ", tmp_path)
    imagenes = tmp_path / "ya" / "images"
    imagenes.mkdir(parents=True)
    csv = tmp_path / "ya" / "labels.csv"
    csv.write_text("x", encoding="utf-8")
    resultado = datos.copiar_dataset(csv, imagenes, destino=tmp_path / "otro")
    assert resultado == (csv, imagenes)
    assert not (tmp_path / "otro").exists()


def test_crear_splits_imagenes_fuera_de_raiz(tmp_path, monkeypatch):
    raiz = tmp_path / "raiz"
    monkeypatch.setattr(datos, "RAIZ", raiz)
    monkeypatch.setattr(datos, "RUTA_SPLITS", raiz / "splits.csv")
    carpeta = tmp_path / "fuera"
    carpeta.mkdir()
    (carpeta / "image_1.jpg").write_bytes(b"x")
    csv = tmp_path / "labels.csv"
    csv.write_text(
        "image_name,text_ocr,text_corrected,humour,sarcasm,offensive,motivational,"
        "overall_sentiment\nimage_1.jpg,a,a,funny,not_sarcastic,not_offensive,"
        "not_motivational,positive\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(datos, "calcular_phash", lambda rutas: ["0" * 16] * len(rutas))
    with pytest.raises(ValueError, match="copiar_dataset"):
        datos.crear_o_cargar_splits(csv, carpeta)


def test_exportar_muestra(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(datos, "RAIZ", tmp_path)
    filas = []
    for i in range(6):
        nombre = f"image_{i}"
        Image.new("RGB", (900, 600), (i * 30, 10, 10)).save(tmp_path / f"{nombre}.jpg")
        filas.append(
            {
                "id": nombre,
                "ruta_imagen": f"{nombre}.jpg",
                "clase": i % 3,
                "particion": "test",
                "grupo_phash": i,
            }
        )
    splits = pd.DataFrame(filas)
    memotion = pd.DataFrame(
        {
            "id": splits["id"],
            "text_corrected": [f"texto {i}" for i in range(6)],
            "sarcasm": "general",
            "offensive": "not_offensive",
            "overall_sentiment": "neutral",
        }
    )
    evidencias = tmp_path / "evidencias"
    evidencias.mkdir()
    (evidencias / "conteos.json").write_text('{"antes_mapeo": 99}', encoding="utf-8")
    monkeypatch.setattr(datos, "EVIDENCIAS", evidencias)
    destino = tmp_path / "muestra"
    muestra = datos.exportar_muestra(splits, memotion, None, destino=destino, n_por_clase=1)
    assert list(muestra.columns) == [
        "id",
        "archivo",
        "sarcasm",
        "offensive",
        "overall_sentiment",
        "clase",
        "clase_nombre",
        "particion",
        "texto_ocr",
        "text_corrected",
        "sin_texto",
    ]
    assert list(pd.read_csv(destino / "splits_ids.csv").columns) == ["id", "clase", "particion"]
    assert json.loads((destino / "conteos.json").read_text())["antes_mapeo"] == 99
    assert len(muestra) == 3
    assert set(muestra["clase"]) == {0, 1, 2}
    for archivo in muestra["archivo"]:
        assert max(Image.open(destino / archivo).size) <= 512
    for nombre in ("muestra.csv", "conteos.json", "splits_ids.csv", "LEEME.md"):
        assert (destino / nombre).exists()
    leeme = (destino / "LEEME.md").read_text(encoding="utf-8")
    assert "Memotion" in leeme
    assert "SemEval" in leeme


def test_calcular_phash_jpeg_truncado_y_archivo_ilegible(tmp_path):
    from PIL import Image

    sana = tmp_path / "sana.jpg"
    ruido = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    Image.fromarray(ruido).save(sana, quality=95)
    datos_jpeg = sana.read_bytes()
    truncada = tmp_path / "truncada.jpg"
    truncada.write_bytes(datos_jpeg[: len(datos_jpeg) * 2 // 3])
    ilegible = tmp_path / "ilegible.jpg"
    ilegible.write_bytes(b"esto no es una imagen")
    hashes = datos.calcular_phash([sana, truncada, ilegible])
    assert isinstance(hashes[0], str)
    assert isinstance(hashes[1], str)
    assert hashes[2] is None
