# Imagen del servicio que sirve el modelo champion (web + REST API estelar).
# Se construye desde docker-compose.yaml (servicio fastapi).
FROM python:3.12-slim

WORKDIR /app

# Dependencias primero, para reutilizar la capa si solo cambia el código.
# El secreto pip_ca es opcional (docker-compose.ca.yaml), para redes con inspección HTTPS.
COPY requirements.txt /requirements.txt
RUN --mount=type=secret,id=pip_ca,mode=0444,required=false \
    set -eu; \
    if [ -s /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install --upgrade pip; \
    pip install --no-cache-dir -r /requirements.txt

# Código de la web: API (app.py), contrato D2 (core.py) y página (index.html).
COPY app.py core.py index.html ./

# Dentro del contenedor la API escucha en todas las interfaces.
ENV STAR_WEB_HOST=0.0.0.0 \
    STAR_WEB_PORT=8801

EXPOSE 8801

CMD ["sh", "-c", "uvicorn app:app --host $STAR_WEB_HOST --port $STAR_WEB_PORT"]
