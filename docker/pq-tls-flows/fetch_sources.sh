#!/bin/bash
# Fetch Argus and argus-clients 5.0.4 (GPL-3.0) as their tag tarballs, checked against the SHA-256 recorded on
# 2026-12-10, into a build directory outside the repository (default ~/.cache/qsh-pq-tls-flows), for the local-only
# P4 image. Nothing fetched here is committed or shipped.
set -euo pipefail
DEST=${1:-${XDG_CACHE_HOME:-$HOME/.cache}/qsh-pq-tls-flows}
mkdir -p "$DEST" && cd "$DEST"
fetch() {  # name repo commit sha256
  curl -sSL --max-time 300 -o "$1" "https://codeload.github.com/openargus/$2/tar.gz/$3"
  echo "$4  $1" | sha256sum -c -
}
fetch argus-5.0.4.tar.gz argus 93dd8296cb374a70a07e65537647c3fe17dc5889 \
  8a32f75ccfcb931c6bcc11c5eff305f10d01e2f30ad90067eb85bf8edb81dbf1
fetch argus-clients-5.0.4.tar.gz clients 62f56ac870ae01c978218bfaa590ebc2b162a4ec \
  246c0628bd54e9cb7a004569c4ebdb89686e8710a9deb28822de09d69a6cbab8
echo "$DEST"
