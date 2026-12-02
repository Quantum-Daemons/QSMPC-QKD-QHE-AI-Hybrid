#!/bin/sh
# Weekly page-load counts for the public demo (docs/deployment.md, "Counting page loads by route"; Round 86, the owner's
# choice of 2026-12-02): the last seven days of the demo's filtered access log - no client address, no header, no TLS
# details and no query string in it - counted by host and route by scripts/count_route_visits.py, and kept as counts
# only, one file per run, under ~/qsh-visits/ on the host. Run by cron as the deploying user; it reads the log inside the
# demo's web container and writes nothing back there. Nothing it writes is published.
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
out="$HOME/qsh-visits"
mkdir -p "$out"; chmod 700 "$out"
cid=$(docker ps -q --filter label=com.docker.compose.project=qsh-demo --filter label=com.docker.compose.service=web | head -1)
[ -n "$cid" ] || { echo "no running qsh-demo web container" >&2; exit 1; }
docker exec "$cid" sh -c 'for f in /data/access/*; do [ -e "$f" ] || continue; case "$f" in *.gz) zcat "$f";; *) cat "$f";; esac; done' \
  | python3 -I "$repo/scripts/count_route_visits.py" --since-days 7 > "$out/$(date -u +%Y-%m-%d).tsv"
