# Muestra del conjunto de prueba (Proyecto 2)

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
