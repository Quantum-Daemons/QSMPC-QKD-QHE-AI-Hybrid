# Addendum to the CTD5G structure pre-registration: the PFCP header of the packets set A finds

Written on 2026-11-29, after that check's results
(`references/telecom-ctd5g-pfcp-structure-preregistration.md`, record
`docs/measurements/telecom-ctd5g-pfcp-structure-2026-11-29.json`) and after the AUC tie correction
(`references/auc-ties-correction-2026-11-29.md`): post hoc throughout, and frozen at its SHA-256 in its script before
the counts below are taken.

## Why

With a tie counted one half, the check's set A (the message-type indicators and the S, MP and FO flags) scores an AUC
of 0.75 for every attack type, and at the check's threshold it flags half of each attack type's packets at a
false-positive rate of 0 on every mixed capture. Its detection rates were the same before the correction, which does
not touch them. The pre-registration's rule expected set A to find nothing. Which header values do the packets it finds
carry that benign packets of their message type do not?

## The counts

On the same thirteen captures, labelled as the CTD5G structure check labels them (its functions, imported, not copied):

1. **Header combinations.** Per attack type, direction (from the attacker's address, to it) and message type: the
   packets' (S, MP, FO) combinations with counts, and the share whose (message type, S, MP, FO) combination never
   occurs among the benign reference's packets; and the benign reference's (S, MP, FO) combinations for that message
   type, with counts.
2. **The fitting sample.** The kNN's 20,000 fitting packets, drawn as the check draws them: per attack type and
   direction, the share of packets whose (message type, S, MP, FO) combination the fitting sample holds fewer than five
   times (the number of neighbours the kNN averages over).
3. **Detection by direction.** Set A, B and C refitted as the check fits them, their capture AUCs held to the check's
   corrected record before anything is written: per mixed capture, cut and attack type, the detection rate at the
   check's threshold of the packets from the attacker and of those to it, apart.

## Stated before the counts

- No criterion decides anything; the page does not change.
- If the packets set A flags are the attacker's and their header combination is missing from the benign reference or
  held fewer than five times in the fitting sample, the findings will name the field that differs; otherwise they will
  say that these counts do not explain set A's detection.

## Not done here

No packet content beyond the PFCP header and the top-level IE types is read, no address or port is a feature (the
attacker's address only splits the directions), and nothing is fitted on attack packets.

## Compute

CPU. Script `scripts/check_ctd5g_pfcp_structure_header.py`; record
`docs/measurements/telecom-ctd5g-pfcp-structure-header-<the run's date>.json`, counts and aggregate figures only.
