# Local tool image for P4 (batch 41): benign TLS 1.3 flows through Argus

This image is built and run on one machine only. It is never pushed, and nothing from it goes into any image the
project ships. It holds Argus and argus-clients 5.0.4, which are GPL-3.0, so they stay out of the project's images.
Only the flow table `ra` prints is committed (`docs/measurements/nidd-pq-tls-flows*.csv`). The check that reads it is
`scripts/nidd_pq_tls_flows_check.py`, frozen by its pre-registration,
`references/telecom-nidd-pq-tls-flows-preregistration.md`.

    D=$(bash docker/pq-tls-flows/fetch_sources.sh)        # two tag tarballs, SHA-256 checked
    docker build -t qsh-local/pq-tls-flows:argus-5.0.4 -f docker/pq-tls-flows/Dockerfile "$D"
    docker run --rm --network none --cap-add NET_ADMIN -e N=200 -e SHAPE=1 \
      -v "$PWD/docker/pq-tls-flows/run_sessions.sh:/run_sessions.sh:ro" -v "$OUT:/out" \
      qsh-local/pq-tls-flows:argus-5.0.4 bash /run_sessions.sh

The container has no network. It shapes only its own loopback (`NET_ADMIN` is scoped to its namespace), and every
session runs inside it. `run_sessions.sh` says what it runs. Its `versions.txt` records the tools' versions and the
capture's packet count and SHA-256.
