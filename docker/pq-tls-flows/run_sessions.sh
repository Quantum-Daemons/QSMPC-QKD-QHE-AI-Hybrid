#!/bin/bash
# P4 of batch 41, inside the local image only: N benign TLS 1.3 sessions per group, interleaved A, B, C, captured on
# the container's own loopback, read by Argus, and printed by ra as one CSV row per flow. Run it as the container's
# root, with NET_ADMIN and no network (`docker run --rm --network none --cap-add NET_ADMIN ...`).
#   A  the client offers X25519 only                       server port 4431
#   B  the client offers X25519MLKEM768 only               server port 4432
#   C  the client sends key shares for both, hybrid first  server port 4433
# Every server is the same: TLS 1.3, groups X25519MLKEM768:X25519, one ECDSA P-256 certificate, -WWW over one
# 4,096-byte file. SHAPE=1 shapes the loopback like a short path (MTU 1,500, TSO, GSO and GRO off, netem delaying
# each packet by 10 ms); SHAPE=0 leaves it as it comes.
set -euo pipefail
N=${N:-200}; SHAPE=${SHAPE:-1}; OUT=${OUT:-/out}
FIELDS="flgs dur proto stos dtos sdsb ddsb sttl dttl shops dhops cause pkts spkts dpkts bytes sbytes dbytes smeansz
  dmeansz load sload dload loss sloss dloss ploss sgap dgap rate srate drate dir state swin dwin svlan dvlan svid dvid
  stcpb dtcpb tcprtt synack ackdat tcpopt dport"
mkdir -p /work && cd /work
if [ "$SHAPE" = 1 ]; then
  ip link set lo mtu 1500
  ethtool -K lo tso off gso off gro off >/dev/null
  tc qdisc add dev lo root netem delay 10ms
fi
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -keyout key.pem -out cert.pem -days 30 \
  -subj /CN=localhost >/dev/null 2>&1
head -c 4096 /dev/urandom > file.bin
for p in 4431 4432 4433; do
  openssl s_server -quiet -accept "127.0.0.1:$p" -cert cert.pem -key key.pem -tls1_3 -groups X25519MLKEM768:X25519 \
    -WWW >/dev/null 2>&1 &
done
sleep 1
tcpdump -i lo -s 0 -U -w "$OUT/capture.pcap" 'tcp and portrange 4431-4433' >/dev/null 2>&1 &
TD=$!
sleep 1
: > "$OUT/failures.txt"
for i in $(seq 1 "$N"); do
  for g in A B C; do
    case $g in A) p=4431; G=X25519 ;; B) p=4432; G=X25519MLKEM768 ;; C) p=4433; G='*X25519MLKEM768:*X25519' ;; esac
    printf 'GET /file.bin HTTP/1.0\r\n\r\n' \
      | timeout 10 openssl s_client -quiet -connect "127.0.0.1:$p" -servername localhost -tls1_3 -groups "$G" \
        >/dev/null 2>&1 || echo "$g $i" >> "$OUT/failures.txt"
  done
done
sleep 2
kill -INT "$TD"; wait "$TD" || true
argus -r "$OUT/capture.pcap" -w "$OUT/flows.argus"
# shellcheck disable=SC2086
ra -r "$OUT/flows.argus" -n -L0 -c , -s $FIELDS > "$OUT/flows.csv"
# The help texts exit non-zero, so each probe is allowed to fail (set -e and pipefail would end the run here).
{ echo "shape=$SHAPE n=$N"; openssl version; { tcpdump --version 2>&1 || true; } | head -1
  { argus -h 2>&1 || true; } | grep -m1 'Argus Version' || true; { ra -h 2>&1 || true; } | grep -m1 'Ra Version' || true
  ip -V; ip link show lo | head -1; tc qdisc show dev lo
  echo "packets $(tcpdump -r "$OUT/capture.pcap" 2>/dev/null | wc -l)"; sha256sum "$OUT/capture.pcap" "$OUT/flows.csv"
} > "$OUT/versions.txt" 2>&1
chown -R "$(stat -c %u:%g "$OUT")" "$OUT"
