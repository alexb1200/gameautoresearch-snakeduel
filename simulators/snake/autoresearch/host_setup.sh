#!/usr/bin/env bash
# One-time setup of the Snake duel worker machine (GCP a2-highgpu-1g, Ubuntu 24.04 deep-learning image).
# Run as root from /opt/snakeduel after the bundle is extracted there. Idempotent.
#
#   - docker compose v2 (Harbor's docker environment needs it) and python3.12-venv
#   - Harbor 0.25.0 in /opt/gar/harbor-venv (the version the Game Autoresearch harness pins)
#   - the batched engine wheel in the system python, which has torch 2.9.1+cu129: the worker interpreter
#   - the unprivileged worker user `arworker`, with all its traffic except loopback rejected
#   - the sandbox images: python:3.12-slim (the programs' image, as in their tournaments) and
#     snakeduel-net:1 (the network's image: CPU torch 2.9.1, numpy, the engine wheel)
set -euo pipefail
ROOT=/opt/snakeduel
WHEEL=$(ls "$ROOT"/gar/dist/snake_engine-*manylinux*.whl | tail -1)

export DEBIAN_FRONTEND=noninteractive
dpkg -s docker-compose-v2 docker-buildx python3.12-venv >/dev/null 2>&1 || {
  apt-get update -q
  apt-get install -y -q docker-compose-v2 docker-buildx python3.12-venv
}
docker compose version

if [ ! -x /opt/gar/harbor-venv/bin/harbor ]; then
  python3 -m venv /opt/gar/harbor-venv
  /opt/gar/harbor-venv/bin/pip install -q "harbor==0.25.0"
fi
/opt/gar/harbor-venv/bin/harbor --version || true

python3 -m pip install -q --break-system-packages --no-deps --force-reinstall "$WHEEL"
python3 -c "import snake_engine, torch, numpy; print('worker python', torch.__version__, numpy.__version__)"

id arworker >/dev/null 2>&1 || useradd -m -s /usr/sbin/nologin arworker
iptables -C OUTPUT -m owner --uid-owner arworker ! -o lo -j REJECT 2>/dev/null \
  || iptables -A OUTPUT -m owner --uid-owner arworker ! -o lo -j REJECT

docker pull -q python:3.12-slim
mkdir -p /opt/gar/netimage
cp "$WHEEL" /opt/gar/netimage/
cat > /opt/gar/netimage/Dockerfile <<EOF
FROM python:3.12-slim
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 \
 && pip install --no-cache-dir numpy==2.3.5
COPY $(basename "$WHEEL") /tmp/
RUN pip install --no-cache-dir --no-deps /tmp/$(basename "$WHEEL") && rm /tmp/*.whl
EOF
docker build -q -t snakeduel-net:1 /opt/gar/netimage
docker run --rm --network none snakeduel-net:1 python -c "import torch, numpy, snake_engine; print('net image', torch.__version__, numpy.__version__)"

# The worker user must not read the opponents' programs: the release (private/opponents) and the bundle's
# copies of the programs are root-only. It needs only its own job folders and the public bench source.
mkdir -p /opt/gar/releases
chmod 711 /opt/gar
chmod 700 /opt/gar/releases "$ROOT/release" "$ROOT/runs"
runuser -u arworker -- cat "$ROOT/release/data/frozen/policies/P3/A/policy.py" >/dev/null 2>&1 \
  && { echo "arworker can read an opponent program"; exit 1; }
runuser -u arworker -- python3 -c "import urllib.request; urllib.request.urlopen('https://pypi.org', timeout=5)" \
  >/dev/null 2>&1 && { echo "arworker reached the network"; exit 1; }
echo HOST SETUP OK
