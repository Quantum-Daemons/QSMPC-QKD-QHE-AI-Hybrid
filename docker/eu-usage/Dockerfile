# The EU usage collector (Round 86, batch 27): docs/deployment.md, "Counting the Agentic AI panel's fetches by country".
# The same Python base as docker/Dockerfile.api, pinned by digest; one dependency, pinned by hash; no shell work at run
# time; by default a user without a home or a login (docker-compose.eu-usage.yml runs it as the host directory's owner).
FROM python:3.12.16-slim-trixie@sha256:e695ab189fa2d082b1c61c69a6b888a5adeca61ceeccad107b1ed2a125721a9e
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt && rm /tmp/requirements.txt \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin collector
COPY collector.py /app/collector.py
USER collector
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
CMD ["python", "/app/collector.py"]
