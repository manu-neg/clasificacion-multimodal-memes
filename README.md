# Proyecto 2: clasificacion multimodal de memes

Clasifica memes en **ofensivo**, **sarcastico** o **positivo** y compara dos enfoques sobre el
mismo conjunto de prueba:

1. **Modelo modular**: OCR (EasyOCR) + ResNet50 sin capa de clasificacion (2048) + DistilBERT
   (768), ambos congelados; los vectores se concatenan y entrenan un MLP de fusion con
   BatchNorm, Dropout, AdamW, pesos de clase y early stopping por F1 macro en validacion.
2. **VLM zero-shot**: Gemma 3 4B-it con un prompt restrictivo que pide una sola palabra
   (Ofensivo, Sarcastico o Positivo), sin entrenamiento.

El informe completo esta en [`informe/Informe_Proyecto2.pdf`](informe/Informe_Proyecto2.pdf).

## Estructura

| Carpeta / archivo | Contenido |
|---|---|
| `src/` | Modulos: `config` (rutas y constantes), `datos` (mapeo, pHash, particion), `ocr`, `vision` (ResNet50), `texto` (DistilBERT), `fusion` (MLP y escalador), `entrenar`, `vlm` (Gemma 3), `evaluar` (F1, AUC, IC bootstrap, matrices, McNemar) |
| `notebooks/` | Cinco cuadernos delgados que solo llaman a `src/`, uno por etapa |
| `tests/` | Pruebas unitarias con pytest (datos de juguete en `tests/fixtures/`) |
| `muestra/` | 30 memes del conjunto de prueba (10 por clase) con etiquetas, texto OCR y predicciones de ambos modelos; ver `muestra/LEEME.md` |
| `informe/` | Informe final |
| `requirements.txt` | Dependencias |

## Datos

Memotion 7K (SemEval-2020 Task 8), descargado de Kaggle con `kagglehub`. Reglas de mapeo a 3
clases, en este orden de prioridad (cualquier otro caso se descarta):

1. `offensive` en {very_offensive, hateful_offensive} -> ofensivo.
2. `sarcasm` en {twisted_meaning, very_twisted} y `offensive` == not_offensive -> sarcastico.
3. `sarcasm` == not_sarcastic, `offensive` == not_offensive y `overall_sentiment` en
   {positive, very_positive} -> positivo.

Los casi duplicados (pHash) se agrupan antes de dividir para que no caigan en particiones
distintas. La particion (70/15/15, estratificada, semilla 42) se guarda una vez y no se regenera.

## Como ejecutar (Google Colab, GPU T4)

1. En Kaggle: aceptar la licencia de **Gemma 3** en Kaggle Models y crear un token de API.
2. En Colab, en Secretos: agregar `KAGGLE_USERNAME` y `KAGGLE_KEY`.
3. Copiar el repositorio a Google Drive y ajustar `RAIZ` en la primera celda de cada cuaderno.
4. Correr los cuadernos en orden:

| Cuaderno | Que hace | Tiempo aprox. |
|---|---|---|
| `01_datos_eda` | descarga, mapeo, pHash, particion, conteos, figura de distribucion | 10-20 min |
| `02_extraccion` | OCR, CER contra el texto corregido, embeddings de imagen y texto | 40-90 min |
| `03_fusion_mlp` | escalador, entrenamiento del MLP y curvas (no lee prueba) | < 5 min |
| `04_vlm_zeroshot` | variantes de prompt en validacion y Gemma sobre prueba | 1-2 h |
| `05_comparacion` | metricas de ambos modelos, matrices de confusion, McNemar, muestra | < 5 min |

Todos los pasos son reanudables: si Colab se desconecta, se vuelve a correr el mismo cuaderno y
el OCR, la cache de embeddings y el VLM siguen donde quedaron.

## Pruebas

```
pip install -r requirements.txt pytest
pytest
```
