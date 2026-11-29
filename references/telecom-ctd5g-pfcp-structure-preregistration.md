# Pre-registration: why CTD5G's PFCP floods separate by message structure

Written and committed on 2026-11-29, on the owner's choice of that day (a batch 15 follow-up: why the floods separate),
after the CTD5G check (`references/telecom-ctd5g-pfcp-preregistration.md`, record
`docs/measurements/telecom-ctd5g-pfcp-2026-11-29.json`), and frozen at its SHA-256 in the script before any of the
comparisons below runs.

## What is known, said first

On the four mixed original captures, kNN on message structure alone (message type, S/MP/FO flags, length, top-level IE
counts) found every flood packet at a false-positive rate under 1 percent, and half of the modification and
SEID-fuzzing packets; the authors' companion paper (arXiv:2611.06225) treats floods as a timing signal. Two
explanations fit: the generator's attack messages are built from templates whose IEs or lengths differ from free5GC's
own messages of the same type, or the core answers the attacks with messages benign traffic never carries.

## The data

The CTD5G check's thirteen original captures, read and labelled exactly as that check does (its script's functions,
imported, not copied), PFCP packets only. Benign reference: every benign-labelled PFCP packet of the nine benign-only
captures.

## The comparisons, counts only

1. **Signatures.** For each attack type and each PFCP message type its packets carry: the number of its packets, and
   the shares whose top-level IE-type sequence (in order), whose IE-type multiset, and whose message length never
   occur among the benign reference's packets of that message type; and the three most frequent sequences on each side,
   as IE-type numbers with counts.
2. **Direction.** The same counts for the attack types' packets from the attacker address and to it, apart.
3. **Ablation.** kNN fitted exactly as the CTD5G check fits it (benign captures 1 to 8, 20,000 fitting packets drawn by
   `numpy.random.default_rng(0)`, the threshold at a false-positive rate of 1 percent on capture 9), on three feature
   sets cut from that check's F-msg columns: A, the message-type indicators and the S, MP and FO flags; B, A and the
   message length; C, all of F-msg (B and the IE counts). Per mixed capture and attack type: the AUC against the
   capture's benign packets and the detection rate at the threshold; and the false-positive rate on those benign
   packets.

## Stated before any figure

- No criterion decides anything; the page does not change.
- If the flood packets' IE sequences or lengths almost never occur among benign packets of the same type, and set A
  does not find them while B or C does, the separation is the generator's construction, and the findings will say so;
  otherwise the separation lies elsewhere and the findings will say that.

## Not done here

No packet content beyond the PFCP header and the top-level IE types and lengths is read, no address or port is a
feature (the attacker's address only splits comparison 2), nothing is fitted on attack packets, and none of the
generator's code is copied or run.

## Compute

CPU. Script `scripts/check_ctd5g_pfcp_structure.py`; record `docs/measurements/telecom-ctd5g-pfcp-structure-<the run's
date>.json`, counts and aggregate figures only.
