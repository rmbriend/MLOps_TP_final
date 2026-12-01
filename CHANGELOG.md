# Cambios

Cambios del proyecto desde la entrega parcial (22/11/2026), en respuesta a la devolución del docente.

## Entrega final

### Serving del modelo dentro de Docker

- La web estelar (`star_web`) tiene su propio `Dockerfile` y corre como el servicio `fastapi` del
  `docker-compose.yaml`, en el puerto 8801. Reemplaza al ejemplo Heart Disease de la plantilla, que se
  eliminó junto con `dockerfiles/fastapi/`.
- El servicio se levanta con los perfiles `mlflow` y `all`, depende de `mlflow` y `s3` y, dentro de la red
  de Docker, usa `http://mlflow:5000` y `http://s3:9000`.
- `star_web/app.py` acepta `STAR_WEB_HOST` para escuchar en `0.0.0.0` dentro del contenedor.
- `docker-compose.ca.yaml` apunta al nuevo contexto de build.
- Los lanzadores `iniciar-web.sh` e `iniciar-web.ps1` quedan como alternativa de desarrollo fuera de
  Docker.

### Promoción con validación y test como holdout

- Cada snapshot se parte en entrenamiento, validación y test (60/20/20), estratificado y con la semilla
  del DAG. Antes la partición era 80/20 y la promoción usaba el mismo test que se reportaba.
- `compare_and_promote_champion` compara candidato y `champion` en validación. El test es un holdout fijo
  para cada snapshot y semilla: no interviene en ninguna decisión y solo se reporta en
  `evaluate_candidate`.
- El run de MLflow registra los tamaños y los IDs (`objid`) de las tres particiones.
- Los tests verifican que las particiones son disjuntas y repetibles, y que la promoción no usa el test.

### Documentación

- El README lista dónde se cumple cada requisito de la consigna y lo que queda pendiente, en lugar de
  marcar todo como completado.
- `STAR_SETUP.md` incluye los comandos para Linux y macOS, además de Windows.
- Se corrigió que `test_star_web.py` no necesitaba instalar nada: requiere `fastapi`, `httpx` y
  `python-dotenv`.
- El diagrama de arquitectura muestra la web dentro de Docker Compose.
- README, `STAR_SETUP.md`, `notebooks/STAR_WORKFLOW.md`, la documentación del DAG y la notebook describen
  la nueva partición y la promoción en validación.

### Código y limpieza

- Todo el código Python (DAG, paquete `star_training`, web y tests) se formateó con black; en particular
  `train_star_model.py`, que estaba compactado sin espacios.
- Se eliminaron archivos que no eran parte del TP: `output/aon/`, `docs/superpowers/` y
  `notebooks/test.ipynb`.
