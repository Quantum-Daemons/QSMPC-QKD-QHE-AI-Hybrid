/**
 * What a secure storage network costs in QKD key, from ITU-T Y.3808's own figures.
 *
 * WHY THIS EXISTS
 *
 * The expensive part of Y.3808's architecture is not the sharing, it is the key. Each share of a
 * (k, n) split is the length of the data, every share moves under a one-time pad, and the pad costs
 * a key bit per share bit, so the key a store consumes is n times the data before anything is read
 * back. Appendix II of Y.3808 (09/2024) gives the rates and two worked figures, and this module
 * reproduces the arithmetic so the page can show it rather than quote it.
 *
 * READ AT SOURCE on 2026-12-17, from the free PDF (T-REC-Y.3808-202409-I!!PDF-E, 2,250,107 bytes,
 * SHA-256 3cf459a0fa122c252a956500c28d04b5379cece35e00533b9387ac71ff8392bc):
 *
 *   - "the key generation rate is about 300 kbit/s for 50 km. The key storage rate of each trusted
 *     node is about 100 kbit/s on average"
 *   - "For a transmitting data size of 100 Gbytes, 2,222 hours of key storage are required."
 *   - "the maximum data size is 329GB (key generation rate:100kbps, interval of share renewal:10
 *     years, number of shareholders:4)"
 *
 * The first worked figure reproduces exactly: 100 GB is 800 Gbit, and 800e9 / 1e5 = 8e6 s =
 * 2,222.2 h. `hoursOfKeyFor` returns it.
 *
 * THE SECOND DOES NOT REPRODUCE, and this file does not pretend otherwise. 100 kbit/s over ten
 * years is about 3.945e12 bytes; divided among four shareholders that is 986 GB, three times the
 * Recommendation's 329 GB, as though the divisor were twelve rather than four. `renewalCeiling`
 * returns the arithmetic it can show its working for and reports Y.3808's printed value beside it,
 * marked as not reproduced. Whoever reads this next: the gap is a factor of 3.0, which is the sort
 * of number that comes from counting a store, a renewal and a read rather than a store alone - but
 * that is a guess, the Recommendation does not say, and a guess must not be printed as a finding.
 */

/** Y.3808 Appendix II's rates, in kbit/s. */
export const Y3808_RATES = {
  /** "about 300 kbit/s for 50 km" - generation on one link. */
  generationAt50km: 300,
  /** "about 100 kbit/s on average" - what a trusted node stores. */
  storagePerTrustedNode: 100,
} as const;

/** Y.3808's printed worked figures, for checking this module against the document. */
export const Y3808_WORKED = {
  /** 100 Gbytes needs 2,222 hours at the storage rate. */
  hoursFor100GB: 2222,
  /** The renewal ceiling as printed: 329 GB. Not reproduced here; see the note above. */
  renewalCeilingGB: 329,
} as const;

const BITS_PER_BYTE = 8;
const SECONDS_PER_HOUR = 3600;
/** Decimal GB, which is what makes the 2,222 hours come out: 100 GB = 800 Gbit. */
export const BYTES_PER_GB = 1e9;

/**
 * Hours of key accumulation one pad of `bytes` needs at `kbitPerSecond`.
 *
 * At Y.3808's 100 kbit/s and 100 GB this returns 2222.22, the document's 2,222.
 */
export function hoursOfKeyFor(bytes: number, kbitPerSecond: number = Y3808_RATES.storagePerTrustedNode): number {
  if (kbitPerSecond <= 0) throw new Error("the key rate must be positive");
  return (bytes * BITS_PER_BYTE) / (kbitPerSecond * 1000) / SECONDS_PER_HOUR;
}

/** Bytes of key a (k, n) store consumes: one pad per share, so n times the data. */
export function keyForStore(dataBytes: number, n: number): number {
  return dataBytes * n;
}

/**
 * Bytes of key a retrieval consumes: k shares travel back, so k times the data.
 *
 * Store plus retrieve is therefore (n + k) times the data. The NICT paper this models
 * (Sci. Rep. 6:28988) reports the end-to-end figure as "about 30 times as long as the original
 * secret data" for its own configuration, which is larger than n + k alone - the masking and MAC
 * traffic is in that number too. This module counts only the pads it can account for, and the page
 * cites the 30x separately rather than deriving it. [survey of 2026-12-17; paper not read here]
 */
export function keyForRetrieve(dataBytes: number, k: number): number {
  return dataBytes * k;
}

export interface RenewalCeiling {
  /** What this module's arithmetic gives, in bytes. */
  bytes: number;
  /** The same in decimal GB. */
  gb: number;
  /** Y.3808's printed figure, which this does not reproduce. */
  printedGB: number;
  /** printed / computed, so the page can state the gap rather than hide it. */
  ratio: number;
  reproduced: false;
}

/**
 * The largest store a renewal interval can afford, by the inputs Y.3808 names.
 *
 * Over `years` a node accumulates `kbitPerSecond` of key; the shares of one store consume `n` pads
 * of the data's length, so the data a renewal period can carry is the accumulation divided by n.
 * With the Recommendation's own inputs (100 kbit/s, 10 years, 4 shareholders) this gives 986 GB
 * against its printed 329 GB.
 */
export function renewalCeiling(
  kbitPerSecond: number = Y3808_RATES.storagePerTrustedNode,
  years = 10,
  n = 4,
): RenewalCeiling {
  const seconds = years * 365.25 * 24 * SECONDS_PER_HOUR;
  const bytes = (kbitPerSecond * 1000 * seconds) / BITS_PER_BYTE / n;
  const gb = bytes / BYTES_PER_GB;
  return {
    bytes,
    gb,
    printedGB: Y3808_WORKED.renewalCeilingGB,
    ratio: gb / Y3808_WORKED.renewalCeilingGB,
    reproduced: false,
  };
}

export type Tier = "otp" | "aes-qkd-hybrid";

export interface TierChoice {
  tier: Tier;
  guarantee: "information-theoretic given the key" | "computational";
  /** Key bytes this tier would spend for the data and the share count. */
  keyBytes: number;
  why: string;
}

/**
 * Y.3808 Appendix II's tiering, as the Recommendation words it.
 *
 * "If the data is highly confidential, OTP is used to encrypt the share for limited size of data. If
 * the data is moderately confidential, the AES-QKD hybrid can be used to encrypt shares. The
 * QKD-AES hybrid expands the key size but compromises computational security."
 *
 * The decision is the operator's, not this function's: `confidentiality` is the operator's
 * classification, and all this does is report what each choice costs and what it gives up. A pool
 * too small for the pad does not silently become the hybrid - the caller is told.
 */
export function tierFor(
  dataBytes: number,
  n: number,
  confidentiality: "high" | "moderate",
  poolBytes: number,
): TierChoice & { poolCovers: boolean } {
  const otpKey = keyForStore(dataBytes, n);
  if (confidentiality === "high") {
    return {
      tier: "otp",
      guarantee: "information-theoretic given the key",
      keyBytes: otpKey,
      why: "highly confidential: a pad per share, for a limited size of data",
      poolCovers: poolBytes >= otpKey,
    };
  }
  const hybridKey = 32 * n;
  return {
    tier: "aes-qkd-hybrid",
    guarantee: "computational",
    keyBytes: hybridKey,
    why: "moderately confidential: a QKD-supplied cipher key per share, which expands the key size and compromises computational security",
    poolCovers: poolBytes >= hybridKey,
  };
}
