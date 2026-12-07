#!/usr/bin/env bash
# Setup of a grading machine (n2-standard-8, Ubuntu 24.04, docker and python:3.12-slim from
# scripts/vm_startup_cpu.sh), as root from /opt/snakeduel after the bundle is extracted there:
# numpy for the arena's host side, and the network's sandbox image built exactly as on the worker.
set -euo pipefail
ROOT=/opt/snakeduel
WHEEL=$(ls "$ROOT"/gar/dist/snake_engine-*manylinux*.whl | tail -1)
until [ -f /var/run/snakeduel-ready ]; do sleep 5; done
export DEBIAN_FRONTEND=noninteractive
dpkg -s python3-numpy >/dev/null 2>&1 || { apt-get update -q; apt-get install -y -q python3-numpy; }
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
python3 -c "import numpy; print('host numpy', numpy.__version__)"
chmod 700 "$ROOT/release" "$ROOT/runs"
echo GRADE HOST SETUP OK
