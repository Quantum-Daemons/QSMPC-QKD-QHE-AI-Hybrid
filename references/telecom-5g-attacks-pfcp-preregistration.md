# Pre-registration: PFCP detection on 5G-Attacks, at packet level with and without the labelling artifact, and at flow level

Written and committed on 2026-11-29, on the owner's choices of that day (both designs: the packet-level replication
with the artifact removed, and the K3Y-style flow level as a secondary), and frozen at its SHA-256 in the script before
the audit runs and before any detector is fitted on this dataset.

## What is known, said first

5G-Attacks (github.com/clem272001/5G-Attacks, Apache-2.0, commit `9d0dac9d012e8635c353a785ace2dc9ce40b8968`) ships three
tshark exports of an Open5GS core (its README), `Datasets/Dataset_{1,2,3}/dataset_{1,2,3}.csv` (semicolon-separated). Its
`Label.py` labels a packet by writing a class into the `ip.opt.time_stamp` column: in an attack capture, a packet whose
IP header is longer than 20 bytes is the attack (0 flood, 1 session deletion, 2 session modification, 5 UPF PDN-0 fault,
6 Restoration-TEID); 3 and 4 mark TCP attacks by source address. Read before this was written, and nothing else: capture
1 is all PFCP and unlabelled (15,228 packets, one address pair); captures 2 and 3 hold 8,482 and 11,796 packets. In
both, every packet of classes 0, 1, 2 and 5 carries a 28-byte IP header and every unlabelled packet a 20-byte one, while
the Restoration-TEID packets (class 6, 20 and 15), which `Label.py` labels by their TEID instead, carry 20; the deletion
and modification attacks are 10 and 15 packets in capture 2 and 10 and 13 in capture 3, sharing address pairs with
normal traffic.

SAGE-5GC (arXiv:2602.03596v3, accepted to ITASEC 2026; code github.com/pralab/sage-5gc, MIT) evaluates normal-only
detectors on this dataset at packet level: trained on capture 1 and capture 2's unlabelled packets, tested on capture 2's
attacks and all of capture 3, with TCP and ICMP removed and a list of address, port and some UDP and PFCP fields dropped
(its `preprocessing/utils.py`); its hyperparameters are chosen on a stratified random part of that test pool. It reports
AUC 0.996 for HBOS and 0.999 to 1.000 for its ensembles. Its dropped list keeps the IP header's other fields, among them
the total length and checksum, which the attack packets' eight bytes of IP options change.

The K3Y PFCP check's application-layer detectors (`references/telecom-pfcp-audit-app-layer-normal-only-preregistration.md`)
read ten flow inputs: the duration in microseconds, the forward and backward packet counts and the counters of PFCP
message types 1, 2, 50, 51, 52, 53 and 55.

## The questions

How much of the packet-level detection on 5G-Attacks survives without the IP header, where the labelling artifact
sits? Does it survive a capture the detector never saw? And do the K3Y-trained flow detectors recognise 5G-Attacks'
attack flows?

## The data

The three exports, read in place from the downloaded tarball (SHA-256
`9d41d94056a3b5e6a7ee71dc33e6c9dde82e0eea5a0eaf9e2d0aca9024ae63cd`). A packet's class is its `ip.opt.time_stamp` as a
number; empty is benign. Packets with `ip.proto` 6 or 1 (TCP, ICMP) are removed, as SAGE-5GC removes them, which also
removes classes 3 and 4.

## Arm A, the audit, run first and changing no arm

Per capture: packets per class; the IP header length per class; for each PFCP message type, the IP total length of
benign and attack packets (counts per value); the number of address pairs carrying each class and the pairs carrying
both benign and attack packets; and each attack class's PFCP message types. Counts only; no address is recorded.

## Arm P, packet level

- **Feature sets.** F-SAGE: every column except SAGE-5GC's dropped list, the TCP columns and the label; columns constant
  over the fitting packets dropped; a non-numeric column encoded by the category codes of the fitting packets (an unseen
  value coded -1); missing values filled by the fitting packets' median (numeric) or most frequent code (encoded), a
  stated simplification of SAGE-5GC's iterative imputer. F-noIP: F-SAGE without any column whose name starts with
  `ip.`. Inputs are standardised by the fitting packets' mean and standard deviation (a zero deviation taken as 1) and
  clipped at 20.
- **Splits.** S-SAGE: SAGE-5GC's split, fitted on capture 1 and capture 2's benign packets, tested on capture 2's attack
  packets and all of capture 3. S-capture: fitted on capture 1 only; tested on capture 2 and, separately, on capture 3,
  each whole. In both, the fitting packets' last 20 percent in file order are held out for the threshold, which is set
  at a false-positive rate of 1 percent on them; no attack packet is read before testing.
- **Detectors**, with the K3Y check's arm O definitions and settings: IForest (`n_estimators=100`, seeds 0 to 4), kNN
  (mean distance to the 5 nearest fitting packets) and HBOS (10 equal-width bins, shares $`(c + 1)/(n + 10)`$). The
  fitting packets for kNN are the first 80 percent, at most 20,000 in file order.

## Arm F, flow level, the secondary

Each capture's UDP packets on port 8805 grouped by unordered address pair and UDP stream, cut into windows of 120 s by
`udp.time_relative` from the stream's first packet; a window's duration is its last packet's time minus its first, in
microseconds; forward packets are those from its first packet's source. Inputs: the K3Y detectors' ten. A window is
malicious if any of its packets carries class 0, 1, 2, 5 or 6. The detectors: the K3Y application-layer teacher (five
seeds) and student, and IForest, kNN and HBOS on Normal flows only, each fitted as the K3Y check fits it but on all four
K3Y days, each day's first 80 percent of flows fitted on and its last 20 percent the validation part; the K3Y labels
are used as they ship, with that check's audit as their caveat. Reported per capture: the windows per label and each malicious window's rank
among its capture's windows under each detector, as counts; no AUC is claimed from so few windows.

## What is measured

Arm P, per split, feature set and detector: the AUC of attack against benign over the test packets, with a 95 percent
interval from 2,000 resamples of the test packets (`numpy.random.default_rng(0)`); per attack class, its AUC against the
test's benign packets and its detection rate at the threshold; the false-positive rate on the test's benign packets. For
IForest, the mean, minimum and maximum over seeds.

## Stated before any figure

- No criterion decides anything on the page; whether a card shows a result is the owner's choice after it.
- Expected, the size not predicted: F-SAGE near SAGE-5GC's figures on S-SAGE; lower figures without the IP header; and
  the classes of 10 to 15 packets with intervals too wide to separate detectors.

## Not done here

No pcap is parsed, no hyperparameter is tuned on attack packets, no TCP attack is scored, and SAGE-5GC's code is not
run.

## Compute

CPU. Script `scripts/check_5g_attacks_pfcp.py`; record `docs/measurements/telecom-5g-attacks-pfcp-<the run's date>.json`,
aggregate figures only, with the tarball's SHA-256.
