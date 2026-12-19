/**
 * Shamir's (k, n) threshold scheme over a prime field, after ITU-T Y.3808's functional model.
 *
 * WHY THIS EXISTS
 *
 * Y.3808 (09/2024), "Integration of quantum key distribution network and secure storage network",
 * clause 8.1, specifies the sharing this file performs: n shareholders, reconstruction from at
 * least k of them, and "with k-1 or fewer shares, the original" is not recoverable. The
 * Recommendation attaches two conditions to the information-theoretic claim and this file cannot
 * satisfy either of them on its own - it says, verbatim, "Provided that the number of corrupted
 * shareholders is less than k, and shares are exchanged through private channels, Shamir's (k, n)
 * threshold scheme ensures information theoretic confidentiality of storage". The private channel
 * is `otp.ts`; non-collusion is an assumption about deployment, not a property of arithmetic.
 *
 * WHAT THIS IS NOT. Every shareholder is this one browser tab, so the separation is notional. The
 * coefficients come from the platform CSPRNG, not from a quantum source. Y.3808 clause 8.3 is
 * explicit that integrity does not come with this: "While this scheme can protect the secrecy of
 * the original data information theoretically, the correctness of the data must inevitably be
 * computational." Nothing here detects a shareholder that returns an altered share; a (k, n) set
 * with one wrong share reconstructs a wrong secret, silently. That is the scheme, not a defect in
 * this implementation, and the page says so.
 *
 * WHY A PRIME FIELD AND NOT GF(256). The browser secret-sharing libraries surveyed on 2026-12-17
 * are almost all GF(2^8) byte-wise (@stablelib/tss, privy-io/shamir-secret-sharing, bc-shamir,
 * SLIP-0039). The NICT line of work this models uses Mersenne prime fields instead - GF(2^m - 1)
 * with m from 521 to 86243 - so a prime field is what reproduces the published architecture. The
 * default below, 2^127 - 1, is the smallest Mersenne prime that carries a useful chunk; a field is
 * named in full wherever a number from this file is shown.
 *
 * THE THRESHOLD IS DEMONSTRATED, NOT ASSERTED. `everySecretFits` takes k-1 shares and any candidate
 * secret and returns the unique polynomial that produces both, so the caller can show that each
 * candidate is exactly as consistent with the shares as the true one. That is the content of the
 * claim in clause 8.1, and it is cheaper to show than to argue.
 */

/** Mersenne primes, the family the NICT papers use. 2^127 - 1 holds a 15-byte chunk. */
export const FIELDS = {
  "2^127-1": (1n << 127n) - 1n,
  "2^521-1": (1n << 521n) - 1n,
} as const;

export type FieldName = keyof typeof FIELDS;

export interface Share {
  /** The shareholder's evaluation point, 1-based: x = 0 would be the secret itself. */
  x: number;
  y: bigint;
}

export interface SplitResult {
  shares: Share[];
  k: number;
  n: number;
  field: FieldName;
  prime: bigint;
}

/** Bytes a single field element can carry without ever reaching the prime. */
export function chunkBytes(field: FieldName): number {
  const bits = FIELDS[field].toString(2).length;
  return Math.floor((bits - 1) / 8);
}

const mod = (a: bigint, p: bigint): bigint => ((a % p) + p) % p;

/** Fermat inverse: p is prime, so a^(p-2) = a^-1. */
function inverse(a: bigint, p: bigint): bigint {
  let base = mod(a, p);
  let exp = p - 2n;
  let out = 1n;
  while (exp > 0n) {
    if (exp & 1n) out = (out * base) % p;
    base = (base * base) % p;
    exp >>= 1n;
  }
  return out;
}

/** A uniform element of [0, p), rejection-sampled so no value is favoured. */
function randomElement(p: bigint, random: (bytes: number) => Uint8Array): bigint {
  const width = Math.ceil(p.toString(2).length / 8);
  for (;;) {
    const bytes = random(width);
    let v = 0n;
    for (const b of bytes) v = (v << 8n) | BigInt(b);
    v >>= BigInt(width * 8 - p.toString(2).length);
    if (v < p) return v;
  }
}

const browserRandom = (bytes: number): Uint8Array => {
  const out = new Uint8Array(bytes);
  crypto.getRandomValues(out);
  return out;
};

/**
 * Split one field element into n shares, any k of which reconstruct it.
 *
 * The polynomial is f(x) = secret + a_1 x + ... + a_{k-1} x^{k-1} with the coefficients drawn
 * uniformly, and share i is f(i). k = 1 is allowed and means every share IS the secret, which the
 * caller should not offer as a threshold; k = n is the n-of-n case.
 */
export function splitElement(
  secret: bigint,
  k: number,
  n: number,
  field: FieldName = "2^127-1",
  random: (bytes: number) => Uint8Array = browserRandom,
): SplitResult {
  const p = FIELDS[field];
  if (!Number.isInteger(k) || !Number.isInteger(n)) throw new Error("k and n must be whole numbers");
  if (k < 1 || n < 1) throw new Error("k and n must be at least 1");
  if (k > n) throw new Error(`k (${k}) cannot exceed n (${n}): no subset would ever reconstruct`);
  if (n > 255) throw new Error("this model holds at most 255 shareholders");
  if (secret < 0n || secret >= p) throw new Error(`the secret must lie in [0, ${field})`);

  const coefficients = [secret];
  for (let i = 1; i < k; i += 1) coefficients.push(randomElement(p, random));

  const shares: Share[] = [];
  for (let x = 1; x <= n; x += 1) {
    const xb = BigInt(x);
    let y = 0n;
    // Horner, highest coefficient first.
    for (let i = coefficients.length - 1; i >= 0; i -= 1) y = mod(y * xb + coefficients[i], p);
    shares.push({ x, y });
  }
  return { shares, k, n, field, prime: p };
}

/** Lagrange interpolation at x = 0 over any k shares. More than k is accepted and ignored past k. */
export function combineElement(shares: Share[], field: FieldName = "2^127-1"): bigint {
  const p = FIELDS[field];
  if (shares.length === 0) throw new Error("no shares to combine");
  const xs = shares.map((s) => s.x);
  if (new Set(xs).size !== xs.length) throw new Error("two shares carry the same x; they cannot interpolate");

  let out = 0n;
  for (let i = 0; i < shares.length; i += 1) {
    let numerator = 1n;
    let denominator = 1n;
    for (let j = 0; j < shares.length; j += 1) {
      if (i === j) continue;
      numerator = mod(numerator * BigInt(-shares[j].x), p);
      denominator = mod(denominator * BigInt(shares[i].x - shares[j].x), p);
    }
    out = mod(out + shares[i].y * numerator % p * inverse(denominator, p), p);
  }
  return out;
}

/**
 * The polynomial that fits k-1 shares AND a chosen secret, which exists for every choice.
 *
 * Returns the n shares it would have produced, so a caller can check that they agree with the
 * k-1 given ones. This is how the page shows that k-1 shares rule nothing out: pick any candidate,
 * get a consistent history. Returns null only when the shares themselves are unusable.
 */
export function everySecretFits(
  known: Share[],
  candidate: bigint,
  n: number,
  field: FieldName = "2^127-1",
): Share[] | null {
  const p = FIELDS[field];
  if (candidate < 0n || candidate >= p) return null;
  if (known.some((s) => s.x === 0)) return null;
  const points: Share[] = [{ x: 0, y: candidate }, ...known];
  if (new Set(points.map((s) => s.x)).size !== points.length) return null;

  // Interpolate at each x in 1..n through the k points (0, candidate) + known.
  const out: Share[] = [];
  for (let x = 1; x <= n; x += 1) {
    let y = 0n;
    for (let i = 0; i < points.length; i += 1) {
      let numerator = 1n;
      let denominator = 1n;
      for (let j = 0; j < points.length; j += 1) {
        if (i === j) continue;
        numerator = mod(numerator * BigInt(x - points[j].x), p);
        denominator = mod(denominator * BigInt(points[i].x - points[j].x), p);
      }
      y = mod(y + points[i].y * numerator % p * inverse(denominator, p), p);
    }
    out.push({ x, y });
  }
  return out;
}

/**
 * Y.3808 Appendix I.3, renewing the shares: new shares for the same secret, independent of the old.
 *
 * Each holder's share gains f(i) of a fresh polynomial whose constant term is zero, so the secret
 * at x = 0 is untouched while every share changes. The Recommendation requires this because
 * "Threshold assumptions for share vulnerability deteriorate over time" (Appendix II) - a holder
 * compromised before a renewal holds a share that no longer combines with the current ones.
 *
 * NOT what the published system does. The NICT TQE paper renews with Pedersen VSS, which is
 * information-theoretically hiding but only computationally binding on the discrete logarithm, and
 * its own authors note a quantum computer breaks that binding. This function performs the
 * re-randomisation only: no commitments, no verification, so a holder that returns a wrong update
 * is not detected. Clause 8.3 again: correctness here is not information-theoretic.
 */
export function renewShares(
  shares: Share[],
  k: number,
  field: FieldName = "2^127-1",
  random: (bytes: number) => Uint8Array = browserRandom,
): Share[] {
  const p = FIELDS[field];
  const zero = splitElement(0n, k, shares.length, field, random);
  const byX = new Map(zero.shares.map((s) => [s.x, s.y]));
  return shares.map((s) => {
    const delta = byX.get(s.x);
    if (delta === undefined) throw new Error(`no renewal term for shareholder ${s.x}`);
    return { x: s.x, y: mod(s.y + delta, p) };
  });
}

// --------------------------------------------------------------------------- //
//  Bytes, in chunks of one field element
// --------------------------------------------------------------------------- //

export interface SplitBytes {
  /** One list of shares per shareholder, each the length of the chunk count. */
  holders: { x: number; ys: bigint[] }[];
  k: number;
  n: number;
  field: FieldName;
  /** Bytes in the original, so the last chunk can be trimmed back. */
  length: number;
}

export function splitBytes(
  data: Uint8Array,
  k: number,
  n: number,
  field: FieldName = "2^127-1",
  random: (bytes: number) => Uint8Array = browserRandom,
): SplitBytes {
  const width = chunkBytes(field);
  const holders = Array.from({ length: n }, (_, i) => ({ x: i + 1, ys: [] as bigint[] }));
  for (let at = 0; at < data.length; at += width) {
    let v = 0n;
    for (let i = at; i < Math.min(at + width, data.length); i += 1) v = (v << 8n) | BigInt(data[i]);
    const { shares } = splitElement(v, k, n, field, random);
    shares.forEach((s, i) => holders[i].ys.push(s.y));
  }
  return { holders, k, n, field, length: data.length };
}

export function combineBytes(split: SplitBytes, use: number[]): Uint8Array {
  const width = chunkBytes(split.field);
  const chosen = split.holders.filter((h) => use.includes(h.x));
  if (chosen.length < split.k) {
    throw new Error(`${chosen.length} shareholders cannot reconstruct: the threshold is ${split.k}`);
  }
  const chunks = chosen[0].ys.length;
  const out = new Uint8Array(split.length);
  let written = 0;
  for (let c = 0; c < chunks; c += 1) {
    const value = combineElement(chosen.map((h) => ({ x: h.x, y: h.ys[c] })), split.field);
    const remaining = split.length - written;
    const take = Math.min(width, remaining);
    // The chunk was built big-endian from `take` bytes, so read the low `take` bytes back out.
    for (let b = take - 1; b >= 0; b -= 1) {
      out[written + b] = Number((value >> BigInt(8 * (take - 1 - b))) & 0xffn);
    }
    written += take;
  }
  return out;
}
