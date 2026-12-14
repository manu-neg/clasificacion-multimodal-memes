"""Carga de Memotion 7K, mapeo a 3 clases, deduplicado pHash, split y muestra (C1)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    CLASES,
    DATOS,
    EVIDENCIAS,
    MUESTRA,
    PROPORCIONES,
    RAIZ,
    RUTA_SPLITS,
    SEMILLA,
    UMBRAL_PHASH,
)

_COLUMNAS_SPLITS = ["id", "ruta_imagen", "clase", "particion", "grupo_phash"]

COLUMNAS_MUESTRA = [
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

_TEXTO_LEEME = """# Muestra del conjunto de prueba (Proyecto 2)

## Aviso de contenido
Esta muestra contiene memes reales de Internet. Algunos incluyen lenguaje ofensivo, odio o
humor de mal gusto. Se incluyen solo con fines academicos y de evaluacion.

## Origen y licencia
- Origen: Memotion 7K, SemEval-2020 Task 8 (Sharma et al., 2020), descargado de Kaggle
  (williamscott701/memotion-dataset-7k).
- Los memes pertenecen a sus autores originales. Uso exclusivamente academico, sin fines
  comerciales ni redistribucion. Las imagenes se reducen a 512 px como maximo.

## Reglas de mapeo a 3 clases (en este orden de prioridad)
1. offensive en {very_offensive, hateful_offensive} -> 0 ofensivo.
2. sarcasm en {twisted_meaning, very_twisted} y offensive == not_offensive -> 1 sarcastico.
3. sarcasm == not_sarcastic, offensive == not_offensive y overall_sentiment en
   {positive, very_positive} -> 2 positivo.
4. Cualquier otro caso se descarta.

## Contenido
- imagenes/: imagenes reducidas de la muestra.
- muestra.csv: id, archivo, sarcasm, offensive, overall_sentiment, clase, clase_nombre,
  particion, texto_ocr, text_corrected, sin_texto (mas pred_mlp, pred_vlm y
  respuesta_cruda_vlm cuando se completa en la notebook 05).
- conteos.json: copia de evidencias/conteos.json (conteos por clase y particion).
- splits_ids.csv: id, clase, particion de todos los ejemplos.
"""


def cargar_memotion(ruta_csv: Path) -> pd.DataFrame:
    """Lee labels.csv de Memotion y agrega la columna id."""
    df = pd.read_csv(ruta_csv)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["image_name"]).reset_index(drop=True)
    for columna in ("text_ocr", "text_corrected"):
        df[columna] = df[columna].fillna("").astype(str)
    df["id"] = df["image_name"].map(lambda nombre: Path(str(nombre).strip()).stem)
    return df


def _normalizar(valor) -> str:
    """Pasa un valor de etiqueta a minusculas sin espacios sobrantes."""
    return valor.strip().lower() if isinstance(valor, str) else ""


def mapear_clase(sarcasmo: str, ofensa: str, sentimiento: str) -> int | None:
    """Devuelve 0, 1, 2 segun las reglas de mapeo (ver README), o None si el meme se descarta."""
    sarcasmo, ofensa, sentimiento = map(_normalizar, (sarcasmo, ofensa, sentimiento))
    if ofensa in {"very_offensive", "hateful_offensive"}:
        return 0
    if sarcasmo in {"twisted_meaning", "very_twisted"} and ofensa == "not_offensive":
        return 1
    if (
        sarcasmo == "not_sarcastic"
        and ofensa == "not_offensive"
        and sentimiento in {"positive", "very_positive"}
    ):
        return 2
    return None


def calcular_phash(rutas: list[Path]) -> list[str | None]:
    """Calcula el pHash hexadecimal de cada imagen (None si no se puede leer)."""
    import imagehash
    from PIL import Image

    hashes = []
    for ruta in rutas:
        try:
            with Image.open(ruta) as imagen:
                hashes.append(str(imagehash.phash(imagen.convert("RGB"))))
        except OSError:
            hashes.append(None)
    return hashes


def agrupar_phash(hashes: list[str], umbral: int = UMBRAL_PHASH) -> list[int]:
    """Agrupa hashes a distancia de Hamming <= umbral (union-find)."""
    valores = np.array([int(h, 16) for h in hashes], dtype=np.uint64)
    padre = list(range(len(valores)))

    def raiz(i: int) -> int:
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for i in range(len(valores)):
        xor = np.ascontiguousarray(valores[i + 1 :] ^ valores[i])
        bits = np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        for j in np.nonzero(bits <= umbral)[0] + i + 1:
            padre[raiz(int(j))] = raiz(i)

    ids: dict[int, int] = {}
    return [ids.setdefault(raiz(i), len(ids)) for i in range(len(valores))]


def dividir(df: pd.DataFrame, semilla: int = SEMILLA) -> pd.DataFrame:
    """Split 70/15/15 estratificado por clase y agrupado por grupo_phash."""
    rng = np.random.default_rng(semilla)
    clase_grupo = df.groupby("grupo_phash")["clase"].agg(lambda s: int(s.mode().min()))
    tamanos = df.groupby("grupo_phash").size()
    asignacion = {}
    for clase in sorted(clase_grupo.unique()):
        grupos = rng.permutation(clase_grupo.index[clase_grupo == clase].to_numpy())
        total = int(tamanos[grupos].sum())
        objetivo = {p: fraccion * total for p, fraccion in PROPORCIONES.items()}
        actual = dict.fromkeys(PROPORCIONES, 0)
        for grupo in grupos:
            deficit = {p: objetivo[p] - actual[p] for p in PROPORCIONES}
            elegida = max(deficit, key=deficit.get)
            asignacion[grupo] = elegida
            actual[elegida] += int(tamanos[grupo])
    resultado = df.copy()
    resultado["particion"] = resultado["grupo_phash"].map(asignacion)
    assert resultado.groupby("grupo_phash")["particion"].nunique().max() <= 1, (
        "un grupo_phash quedo en dos particiones"
    )
    return resultado


def copiar_dataset(
    ruta_csv: Path, carpeta_imagenes: Path, destino: Path = DATOS / "memotion"
) -> tuple[Path, Path]:
    """Copia labels.csv e imagenes bajo RAIZ (reanudable); devuelve (csv, carpeta imagenes)."""
    carpeta_imagenes = Path(carpeta_imagenes)
    if carpeta_imagenes.resolve().is_relative_to(RAIZ.resolve()):
        return Path(ruta_csv), carpeta_imagenes
    destino = Path(destino)
    destino_imagenes = destino / "images"
    destino_imagenes.mkdir(parents=True, exist_ok=True)
    nuevo_csv = destino / "labels.csv"
    shutil.copyfile(ruta_csv, nuevo_csv)
    origenes = [ruta for ruta in sorted(carpeta_imagenes.iterdir()) if ruta.is_file()]
    copiadas = 0
    for i, origen in enumerate(origenes, start=1):
        copia = destino_imagenes / origen.name
        if not (copia.exists() and copia.stat().st_size == origen.stat().st_size):
            shutil.copyfile(origen, copia)
            copiadas += 1
        if i % 500 == 0:
            print(f"Copiadas {i}/{len(origenes)} imagenes")
    print(f"Imagenes: {len(origenes)} en total, {copiadas} copiadas, destino {destino_imagenes}")
    return nuevo_csv, destino_imagenes


def crear_o_cargar_splits(ruta_csv_memotion: Path, carpeta_imagenes: Path) -> pd.DataFrame:
    """Lee splits.csv si existe; si no, lo crea una sola vez y lo guarda."""
    if RUTA_SPLITS.exists():
        return pd.read_csv(RUTA_SPLITS)
    memotion = cargar_memotion(ruta_csv_memotion)
    memotion["clase"] = [
        mapear_clase(s, o, v)
        for s, o, v in zip(
            memotion["sarcasm"], memotion["offensive"], memotion["overall_sentiment"], strict=True
        )
    ]
    memotion = memotion.dropna(subset=["clase"]).copy()
    memotion["clase"] = memotion["clase"].astype(int)
    memotion["ruta"] = [Path(carpeta_imagenes) / str(n).strip() for n in memotion["image_name"]]
    existe = [ruta.exists() for ruta in memotion["ruta"]]
    print(f"Filas etiquetadas sin archivo de imagen (descartadas): {existe.count(False)}")
    memotion = memotion[existe].reset_index(drop=True)
    fuera = [ruta for ruta in memotion["ruta"] if not ruta.is_relative_to(RAIZ)]
    if fuera:
        raise ValueError(
            f"Imagenes fuera de RAIZ ({RAIZ}), por ejemplo {fuera[0]}; "
            "usa copiar_dataset para copiarlas bajo RAIZ."
        )
    hashes = calcular_phash(list(memotion["ruta"]))
    legibles = [h is not None for h in hashes]
    print(f"Imagenes ilegibles (descartadas): {legibles.count(False)}")
    memotion = memotion[legibles].reset_index(drop=True)
    memotion["grupo_phash"] = agrupar_phash([h for h in hashes if h is not None])
    memotion["ruta_imagen"] = [ruta.relative_to(RAIZ).as_posix() for ruta in memotion["ruta"]]
    splits = dividir(memotion)[_COLUMNAS_SPLITS]
    RUTA_SPLITS.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(RUTA_SPLITS, index=False)
    return splits


def contar(df: pd.DataFrame, antes_mapeo: int | None = None) -> dict:
    """Conteos por clase y particion con el esquema de conteos.json."""
    por_particion = {
        particion: {
            nombre: int(((df["particion"] == particion) & (df["clase"] == i)).sum())
            for i, nombre in enumerate(CLASES)
        }
        for particion in PROPORCIONES
    }
    return {
        "antes_mapeo": antes_mapeo,
        "descartados": None if antes_mapeo is None else antes_mapeo - len(df),
        "duplicados_phash": int(len(df) - df["grupo_phash"].nunique()),
        "por_particion": por_particion,
    }


def guardar_json(obj: dict, ruta: Path) -> None:
    """Guarda un dict como JSON UTF-8 con sangria."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def graficar_distribucion(conteos: dict, ruta: Path) -> None:
    """Dibuja barras de clases por particion y las guarda como PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    particiones = list(conteos["por_particion"])
    ancho = 0.25
    figura, eje = plt.subplots(figsize=(7, 4))
    for k, nombre in enumerate(CLASES):
        valores = [conteos["por_particion"][p][nombre] for p in particiones]
        posiciones = [i + (k - 1) * ancho for i in range(len(particiones))]
        eje.bar(posiciones, valores, width=ancho, label=nombre)
    eje.set_xticks(range(len(particiones)), particiones)
    eje.set_ylabel("ejemplos")
    eje.set_title("Distribucion de clases por particion")
    eje.legend()
    figura.tight_layout()
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta, dpi=120)
    plt.close(figura)


def exportar_muestra(
    splits: pd.DataFrame,
    memotion: pd.DataFrame,
    ocr: pd.DataFrame | None,
    destino: Path = MUESTRA,
    n_por_clase: int = 10,
    lado: int = 512,
    semilla: int = SEMILLA,
) -> pd.DataFrame:
    """Exporta la muestra del test para el docente."""
    from PIL import Image

    destino = Path(destino)
    (destino / "imagenes").mkdir(parents=True, exist_ok=True)
    test = splits[splits["particion"] == "test"]
    partes = [
        grupo.sample(n=min(n_por_clase, len(grupo)), random_state=semilla)
        for _, grupo in test.groupby("clase")
    ]
    muestra = pd.concat(partes).sort_values(["clase", "id"]).reset_index(drop=True)
    etiquetas = memotion.drop_duplicates("id").set_index("id")
    for columna in ("sarcasm", "offensive", "overall_sentiment"):
        muestra[columna] = muestra["id"].map(etiquetas[columna])
    muestra["text_corrected"] = muestra["id"].map(etiquetas["text_corrected"]).fillna("")
    if ocr is None:
        muestra["texto_ocr"] = ""
        muestra["sin_texto"] = ""
    else:
        indexado = ocr.set_index("id")
        muestra["texto_ocr"] = muestra["id"].map(indexado["texto_ocr"]).fillna("")
        muestra["sin_texto"] = muestra["id"].map(indexado["sin_texto"])
    muestra["clase_nombre"] = [CLASES[c] for c in muestra["clase"]]
    muestra["archivo"] = [f"imagenes/{i}.jpg" for i in muestra["id"]]
    for ruta_imagen, archivo in zip(muestra["ruta_imagen"], muestra["archivo"], strict=True):
        with Image.open(RAIZ / ruta_imagen) as imagen:
            reducida = imagen.convert("RGB")
        reducida.thumbnail((lado, lado))
        reducida.save(destino / archivo, quality=85)
    muestra = muestra[COLUMNAS_MUESTRA]
    muestra.to_csv(destino / "muestra.csv", index=False)
    conteos_evidencia = EVIDENCIAS / "conteos.json"
    if conteos_evidencia.exists():
        shutil.copyfile(conteos_evidencia, destino / "conteos.json")
    else:
        guardar_json(contar(splits), destino / "conteos.json")
    splits[["id", "clase", "particion"]].to_csv(destino / "splits_ids.csv", index=False)
    (destino / "LEEME.md").write_text(_TEXTO_LEEME, encoding="utf-8")
    return muestra
