# Pre-registration: PFCP detection on CTD5G, its labels re-derived from its own markers, normal-only on unseen captures

Written and committed on 2026-11-29, on the owner's choice of that day (re-derive the authors' labelling on the original
captures), and frozen at its SHA-256 in the script before any detector is fitted on CTD5G.

## What is known, said first

CTD5G (Hoger, Owezarski and Durand Nauze, Zenodo 15853959, version 1.0, 2025-07-10, GPL-3.0-or-later; archive SHA-256
`78bc3385ee9311e8f70e846478d62b3a2a1e7ee592107c4a550c378eb5be92f2`) holds free5GC control traffic in nine benign-only and
four mixed captures, each in an "original" and a "processed" version. Its generator (github.com/thomas-hoger/CTD-5G,
GPL-3.0) brackets every benign and attack procedure with marker packets on UDP port 9999 (an identifier, a start flag, an
attack flag and the procedure's name) and sends attacks from one address, 10.100.200.66; its published labelling
(`post_process/trace_labelling.py`) labels a packet as an attack when it comes from or goes to that address, types it by
the open marker interval, and rewrites the attacker's and the generator's addresses to random core addresses in the
processed version. Read before this was written, and nothing else: in the first mixed original capture, 877 marker
windows (288 attacks of ten types: modify_dupl, flood_etablishment, cn_mitm, seid_fuzzing, applicative_scan,
uplink_spoofing, fuzz, modify_drop, flood_deletion, pfcp_in_gtp) and every one of the 9,066 PFCP packets from
10.100.200.66 inside an attack window; and its processed counterpart's PFCP payloads differ from the original's (the
rewriting reaches inside the messages), so labels cannot be moved onto the processed captures by position. The
authors' companion paper (Hoger and Owezarski, arXiv:2611.06225, 2026) models 5G exchanges as a continuous-time graph;
earlier reading reported that in their capture the flood attacks' messages match benign ones in content, so floods show
only in time.

## The questions

Does a normal-only detector of PFCP messages, fitted on benign captures, find CTD5G's PFCP attacks in captures it never
saw? Is it the messages' structure or their recent rate that finds them?

## The data and the labels

The thirteen original captures, read in place from the archive by the repository's own pcap reader
(`scripts/pcap_lite.py`, standard library only, with its tests). Each capture's packets are labelled in file order by
the authors' algorithm as published, re-implemented here rather than copied: a marker packet opens or closes its
interval (attack or benign); any other IPv4 packet is an attack when its source or destination is 10.100.200.66; it is
typed by the open attack interval if it is an attack and one is open, else by the open benign interval, else it is
"unknown" and excluded (and counted). Only PFCP packets (UDP port 8805 at either end) are scored. Attacks outside PFCP
(cn_mitm, applicative_scan, fuzz, uplink_spoofing, and pfcp_in_gtp, whose PFCP travels inside GTP-U) are therefore not
scored and are counted.

## The features, with no address and no port

Each PFCP packet: its message type (one indicator per type seen in the fitting packets, plus one for any other), its
S, MP and FO flags, its message length, the number of its top-level information elements, and their count per IE type
for the 40 types most frequent in the fitting packets (others summed into one count). That is F-msg. F-rate adds, per
capture in time order, the number of PFCP messages in the preceding 1 s and 10 s, and of the same message type in the
preceding 1 s and 10 s. Inputs are standardised by the fitting packets' mean and standard deviation (a zero deviation
taken as 1) and clipped at 20.

## The split and the detectors

Fitted on the PFCP packets of benign-only captures 1 to 8, the threshold set at a false-positive rate of 1 percent on
benign-only capture 9, each in the archive's own numbering; tested on each mixed capture's PFCP packets. A benign-only
capture's attack-labelled packets, if any, are counted and left out. Detectors, with the K3Y check's arm O settings:
IForest (`n_estimators=100`, seeds 0 to 4), HBOS (10 equal-width bins, shares $`(c + 1)/(n + 10)`$) and kNN (mean
distance to the 5 nearest of 20,000 fitting packets drawn by `numpy.random.default_rng(0)`).

## What is measured

Per mixed capture, feature set and detector: the AUC of attack against benign PFCP packets, with a 95 percent interval
from 2,000 resamples; per attack type, its AUC against the capture's benign packets and its detection rate at the
threshold; the false-positive rate on its benign packets; for IForest, the mean, minimum and maximum over seeds. And
the labelling's counts: packets per type, unknown packets, and attacker packets outside an attack interval.

## Stated before any figure

- No criterion decides anything on the page; whether a card shows a result is the owner's choice after it.
- Expected, the size not predicted: F-rate finds the floods better than F-msg; the modification and SEID-fuzzing
  attacks, which change message content, are where F-msg can help.

## Not done here

No processed capture is used, no label is moved onto one, no address or port is a feature, no hyperparameter is tuned
on attack packets, and none of the generator's code is copied or run.

## Compute

CPU. Script `scripts/check_ctd5g_pfcp.py`; record `docs/measurements/telecom-ctd5g-pfcp-<the run's date>.json`,
aggregate figures only, with the archive's SHA-256.
