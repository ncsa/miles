# Miles voice assistant, containerized.
#
#   docker build -t miles .
#   docker run --rm -p 5005:5005 -e MILES_HTTP=1 -e LUMEN_API_KEY=... \
#       -e ELEVENLABS_API_KEY=... -v "$PWD/documents:/app/documents:ro" miles
#
# Usually started by the `deployments` fleet (../deployments), which mounts
# documents/ + users.csv and forwards the keys. Neither user documents nor
# secrets are baked in (see .dockerignore): the image carries only code and
# config. MILES_HTTP=1 serves plain HTTP (Traefik terminates TLS out front).
FROM python:3.12-slim

ENV MILES_HOST=0.0.0.0 \
    MILES_PORT=5005 \
    MILES_HTTP=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 5005

# server.py binds MILES_HOST:MILES_PORT; MILES_HTTP=1 serves plain HTTP
# (for running behind Traefik). See README.md.
CMD ["python", "server.py"]
