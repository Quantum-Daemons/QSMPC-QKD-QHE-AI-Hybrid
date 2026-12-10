# Pre-registration: the shipped 5G-NIDD detectors on benign TLS 1.3 flows whose key exchange moves to a hybrid ML-KEM group

Written and committed on 2026-12-10 on the owner's choice of that day (batch 41, item P4: CPU only, pre-registered
and frozen). It is frozen at its SHA-256 in `scripts/nidd_pq_tls_flows_check.py` before the decision's sessions are
captured and before any model scores a captured flow. Nothing on the pages changes because of this check.

## What is known, said first

- The detectors. Three shipped models read 5G-NIDD's Argus flow records:
  - `telecom_ids.nidd`, the gradient-boosted teacher. It takes 46 inputs, ten of them categorical, and its ONNX graph
    is pinned in `models/hub_file_hashes.json`.
  - `telecom_ids.nidd_federated`, the linear student the two base stations train together under pairwise masks. It
    takes 36 numeric inputs. Its ONNX graph, pinned the same way, standardises and clips its own inputs.
  - `telecom_ids.square_network`, the telecom page's encrypted 5G-NIDD model. It takes 30 numeric inputs and has one
    square activation. Its file, `web/public/data/telecom_nidd/square_network.json`, is read as served, and its SHA-256
    is recorded. Before freezing, a numpy forward pass of that file (centre, scale, clip, a dense layer, a square, a
    dense layer) read its own 2,048 held-out flows with accuracy 0.9917.
- The corpus. All three were fitted on 5G-NIDD (University of Oulu, CC BY 4.0): Argus records of a 5G test network's
  traffic, captured in August 2022. The paper, as read, does not state the Argus version.
- What a hybrid group changes on the wire. The TLS 1.3 key share for X25519 is 32 bytes. For X25519MLKEM768 it is 1,216
  bytes from the client and 1,120 bytes from the server. The first two messages grow by about 1.2 kB each, and the rest
  of the session is the same.
- Before freezing, two things were run, and only these two:
  - The capture pipeline, on 2 sessions per group on each path, to check that it yields one Argus record per session
    with every input the models read. It did: 6 records on each path, every column named as the models name it.
    Those records were read. On the decision path:
    - A: 21 packets, 1,130 bytes from the client and about 6,130 from the server;
    - B: 22 packets, 2,306 bytes and about 7,274;
    - C: 24 to 25 packets, 2,418 to 2,484 bytes and about 7,340;
    - in every record: round trip 0.020 s, `Dir` `->`, `State` `FIN`, `TcpOpt` `Mws   T`.

    No model scored any of them.
  - The scoring script's input path, on the corpus's own rows. On the first 2,000 rows of the wide export, its
    encoding equals `load_5g_nidd`'s, and the three models read those rows with accuracy 0.999, 0.998 and 0.998. No
    P4 flow was read.
- Not known before freezing: how any of the three models reads flows like these, in any group.

## The question

When benign TLS 1.3 sessions move their key exchange from X25519 to the hybrid X25519MLKEM768, which only enlarges
their first two messages, do the shipped 5G-NIDD detectors read the flows differently?

## Traffic, fixed here

- A local tool image (`docker/pq-tls-flows/`), built from `debian:trixie-slim` pinned by digest. It holds OpenSSL
  3.5.10, tcpdump 4.99.5, iproute2 6.15.0 and ethtool as Debian ships them. It also holds Argus and argus-clients
  5.0.4, built from their tag tarballs (SHA-256 checked).
- Argus is GPL-3.0. The image is built and run on this machine only and is never pushed. Nothing from it goes into any
  image or file the project publishes, except the flow tables `ra` prints and the run notes.
- The container has no network. Inside it:
  - three `openssl s_server` instances, each with groups `X25519MLKEM768:X25519`, one ECDSA P-256 self-signed
    certificate and `-WWW` over one 4,096-byte file, TLS 1.3 only;
  - three client groups, each a new `openssl s_client` per session (a full handshake, no resumption). Each client
    sends one `GET` for the file and reads the response until the server closes:
    - A: offers X25519 only (server port 4431);
    - B: offers X25519MLKEM768 only (port 4432);
    - C: sends key shares for both, hybrid first, as browsers do (port 4433).
- 200 sessions per group, interleaved A, B, C.
- The decision path. The container's loopback is shaped like a short real path: MTU 1,500, TSO, GSO and GRO off, and
  netem delaying each packet by 10 ms (a round trip of about 20 ms). This is `SHAPE=1` in
  `docker/pq-tls-flows/run_sessions.sh`.
- A descriptive path, deciding nothing: the same run on the loopback as it comes (MTU 65,536, no delay, offloads as
  set; `SHAPE=0`).
- Per path: one tcpdump capture, read by Argus with its defaults. `ra` prints one CSV row per flow record, with the
  models' inputs and the destination port. The destination port names the group.

## Inputs, fixed here

- The inputs are built from the CSV as `load_5g_nidd` builds them:
  - a categorical value maps to its index in the published vocabulary, matched after trimming spaces on both sides
    (each vocabulary stays unique when trimmed);
  - a missing value, or one the vocabulary does not hold, becomes -1, and so does every missing number.
- The teacher reads all 46 inputs. The federated student reads its 36 from its own `weights.json` list, and the square
  network its 30 from its own file.
- A flow is in the analysis if its protocol is TCP and its destination port names a group. A group with fewer than 190
  such flows on the decision path is "not testable".

## Measures and decisions, fixed here

- M1. For each model, path and group: the count of each predicted class, and the fraction read as Benign with its
  two-sided 95% Clopper-Pearson interval.
- M2. For each model, on the decision path: the fraction read as Benign in B against A, and in C against A, each by a
  two-sided Fisher exact test at $`0.05/6`$ (three models, two comparisons). A comparison with a group that is not
  testable is not decided.
- M3, descriptive. For each of the teacher's 36 numeric inputs, on each path: its median in each group, and the
  two-sample Kolmogorov-Smirnov statistic of B against A and of C against A.

Claim H1: on the decision path, at least one of the three models reads B or C as Benign at a different rate from A
(an M2 test below $`0.05/6`$). H1 "fails" if every decided comparison is at or above that level, and it is "not
decided" if no comparison is decided.

The claim is reported as found whichever way it comes out. M1, M3 and the descriptive path decide nothing.

## What is recorded

- `docs/measurements/nidd-pq-tls-flows.csv` and `docs/measurements/nidd-pq-tls-flows-loopback.csv`: the flow tables,
  as `ra` printed them. They hold no address and no source port.
- `docs/measurements/nidd-pq-tls-flows-run.txt` and `docs/measurements/nidd-pq-tls-flows-loopback-run.txt`: each run's
  tool versions, loopback settings, packet count, and the SHA-256 of the capture and of the flow table. The captures
  themselves are not committed.
- `docs/measurements/nidd-pq-tls-flows.json`: every M1, M2 and M3 figure, the SHA-256 of the graphs, of the page file
  and of the flow tables, and this file's SHA-256.

## What will not be claimed

- That these flows are 5G traffic, or are like the corpus's. They are loopback sessions inside one container, so their
  TTL, addresses, VLAN and timing are nothing like a 5G core's. Only the difference between groups is the subject.
- That any model's verdict on these flows is right or wrong. Every session is benign, and the absolute rates describe
  out-of-distribution input.
- That a network moving to hybrid TLS would see any given alarm rate.
