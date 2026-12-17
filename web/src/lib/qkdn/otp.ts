/**
 * A one-time pad over a finite key pool, and the tier Y.3808 falls back to when the pool runs dry.
 *
 * WHY THIS EXISTS
 *
 * ITU-T Y.3808 (09/2024) clause 8.2 has the shares of a secure storage network travelling over
 * "private channels supported by QKDN", which clause 6 spells out as OTP encryption with keys the
 * QKDN supplies. A one-time pad costs one key bit per message bit, and the Recommendation does not
 * leave the consequence implicit - Appendix II, verbatim: "When encrypting with OTP, the amount of
 * encrypted data is limited to the amount of storage of keys. For a transmitting data size of 100
 * Gbytes, 2,222 hours of key storage are required. Therefore, there is a limit to supporting SSN
 * only with OTP."
 *
 * So the interesting part of an OTP model is not the exclusive-or. It is the accounting: that the
 * pool is finite, that every byte spent is gone, and that nothing can spend the same byte twice.
 * `KeyPool` below issues from the front and keeps no way back, so reuse is not refused by a check
 * that could be removed - there is no API that returns a segment already issued.
 *
 * WHAT THIS IS NOT. The pool is filled from the platform CSPRNG, never from a QKD link, and this
 * file never reaches a key management entity: no ETSI GS QKD 014 or 020 call, by the owner's
 * decision of 2026-12-13 that the ETSI key supply belongs to the testbed. A pad drawn from a
 * CSPRNG gives computational secrecy whatever the arithmetic does, which is the honest label and
 * the one the page carries. OTP also provides no integrity at all: flipping a ciphertext bit flips
 * the plaintext bit, and nothing here notices.
 */

export type Guarantee = "information-theoretic given the key" | "computational";

export interface Spend {
  /** Where in the pool's issue order this segment came from, for the ledger the page shows. */
  from: number;
  to: number;
  bytes: number;
}

/**
 * Bytes handed out once, in order, and never again.
 *
 * `issued` only ever grows. There is deliberately no `rewind`, no `release` and no way to name a
 * past segment: a two-time pad cannot be reached through this API.
 */
export class KeyPool {
  private readonly key: Uint8Array;

  private issued = 0;

  readonly history: Spend[] = [];

  constructor(key: Uint8Array) {
    this.key = key;
  }

  /** A pool of `bytes` random bytes. The source is the CSPRNG, not a QKD link. */
  static random(bytes: number): KeyPool {
    const key = new Uint8Array(bytes);
    // getRandomValues refuses more than 65536 bytes in one call.
    for (let at = 0; at < bytes; at += 65536) {
      crypto.getRandomValues(key.subarray(at, Math.min(at + 65536, bytes)));
    }
    return new KeyPool(key);
  }

  get total(): number {
    return this.key.length;
  }

  get spent(): number {
    return this.issued;
  }

  get remaining(): number {
    return this.key.length - this.issued;
  }

  /** Issue `bytes`, or throw naming the shortfall. The caller cannot ask for the same bytes twice. */
  take(bytes: number): { segment: Uint8Array; spend: Spend } {
    if (!Number.isInteger(bytes) || bytes < 0) throw new Error("bytes must be a whole number");
    if (bytes > this.remaining) {
      throw new KeyExhausted(bytes, this.remaining);
    }
    const from = this.issued;
    const segment = this.key.slice(from, from + bytes);
    this.issued += bytes;
    const spend: Spend = { from, to: this.issued, bytes };
    this.history.push(spend);
    return { segment, spend };
  }
}

/** Thrown when the pool cannot cover a message; carries what Y.3808's tiering needs to decide. */
export class KeyExhausted extends Error {
  constructor(readonly wanted: number, readonly available: number) {
    super(`the key pool holds ${available} bytes and this needs ${wanted}: ${wanted - available} short`);
    this.name = "KeyExhausted";
  }
}

export interface Sealed {
  cipher: Uint8Array;
  /** Key bytes spent. For a pad this equals cipher.length, which the gate checks as a number. */
  keyBytes: number;
  guarantee: Guarantee;
  tier: "otp" | "aes-qkd-hybrid";
  spend?: Spend;
}

/** One key bit per message bit, taken from the pool and never reissued. */
export function otpSeal(data: Uint8Array, pool: KeyPool): Sealed {
  const { segment, spend } = pool.take(data.length);
  const cipher = new Uint8Array(data.length);
  for (let i = 0; i < data.length; i += 1) cipher[i] = data[i] ^ segment[i];
  return {
    cipher,
    keyBytes: segment.length,
    guarantee: "information-theoretic given the key",
    tier: "otp",
    spend,
  };
}

/** The same exclusive-or with the segment the sender spent. Wrong segment, wrong plaintext, no error. */
export function otpOpen(cipher: Uint8Array, segment: Uint8Array): Uint8Array {
  if (segment.length < cipher.length) {
    throw new Error(`the key segment is ${segment.length} bytes and the ciphertext ${cipher.length}`);
  }
  const out = new Uint8Array(cipher.length);
  for (let i = 0; i < cipher.length; i += 1) out[i] = cipher[i] ^ segment[i];
  return out;
}

/**
 * Y.3808 Appendix II's second tier, for when the pool cannot cover the data.
 *
 * Verbatim: "If the data is highly confidential, OTP is used to encrypt the share for limited size
 * of data. If the data is moderately confidential, the AES-QKD hybrid can be used to encrypt
 * shares. The QKD-AES hybrid expands the key size but compromises computational security."
 *
 * So the Recommendation's own answer to exhaustion is a keyed cipher under a QKD-supplied key, with
 * the guarantee downgraded and said out loud. This takes 32 bytes from the pool as an AES-256-GCM
 * key, whatever the message length, and labels the result computational. AES-GCM also brings an
 * authentication tag, so this tier has integrity where the pad has none - which is worth saying,
 * because it is the opposite of the ordering a reader expects.
 */
export async function hybridSeal(data: Uint8Array, pool: KeyPool): Promise<Sealed> {
  const { segment, spend } = pool.take(32);
  const iv = new Uint8Array(12);
  crypto.getRandomValues(iv);
  const key = await crypto.subtle.importKey("raw", segment as BufferSource, "AES-GCM", false, ["encrypt"]);
  const sealed = new Uint8Array(
    await crypto.subtle.encrypt({ name: "AES-GCM", iv: iv as BufferSource }, key, data as BufferSource),
  );
  const cipher = new Uint8Array(iv.length + sealed.length);
  cipher.set(iv, 0);
  cipher.set(sealed, iv.length);
  return { cipher, keyBytes: segment.length, guarantee: "computational", tier: "aes-qkd-hybrid", spend };
}

export async function hybridOpen(cipher: Uint8Array, segment: Uint8Array): Promise<Uint8Array> {
  const iv = cipher.subarray(0, 12);
  const body = cipher.subarray(12);
  const key = await crypto.subtle.importKey("raw", segment as BufferSource, "AES-GCM", false, ["decrypt"]);
  return new Uint8Array(
    await crypto.subtle.decrypt({ name: "AES-GCM", iv: iv as BufferSource }, key, body as BufferSource),
  );
}
