// Round 86, batch 46 (PQ24): this tab's own browser as a second implementation of ML-DSA and ML-KEM.
//
// Everything this project signs -- the AI provenance records, the MCP envelopes -- goes through @noble/post-quantum.
// The ACVP vectors elsewhere on /validations check that library against the standard, which is worth doing, but a bug
// the library holds alone would pass them: the vectors and the code under test are read by the same implementation.
// Chrome 155 and later ship ML-DSA and ML-KEM in WebCrypto, written by other people in another language. This walks
// the same seeds through both, here, and reports whether they agree.
//
// It is a check between two implementations, not a validation of either. Neither is a validated module.
//
// What the browser's API does and does not allow, probed on Chrome 157 (2026-12-17):
//   - importKey("raw-seed", ...) accepts FIPS 204's 32-byte seed and FIPS 203's 64-byte d || z, and returns a PRIVATE
//     key only. There is no route from a seed to the public key: exportKey("raw-public") and exportKey("spki") raise
//     InvalidAccessError on a private key, and the usages ["sign","verify"] are refused outright. So agreement on key
//     generation is shown by its effect: the browser signs with a key it built from the seed, and the public key
//     @noble built from the same seed verifies that signature. Two different expansions could not both verify.
//   - Signing is hedged, so the same message signed twice gives different bytes. Signatures are never compared
//     directly; verification is checked each way instead.
//   - ML-KEM encapsulation is randomised too, so the check is decapsulation each way.
//   - A damaged ciphertext does not raise. ML-KEM rejects implicitly (FIPS 203, 7.3) and returns a DIFFERENT shared
//     secret, which is what this requires -- an implementation that threw there would be the wrong one.
//   - Chrome 157 offers ML-DSA-44/65/87 and ML-KEM-768/1024, and does not recognise ML-KEM-512.
//
// Firefox and Safari have none of these yet. That is reported as "this browser does not offer it", with the reason,
// and is not a failure of anything.

import { ml_dsa65 } from "@noble/post-quantum/ml-dsa.js";
import { ml_kem768 } from "@noble/post-quantum/ml-kem.js";

// TypeScript's DOM lib does not describe WebCrypto's post-quantum additions yet: "raw-seed" and "raw-public" are not
// in KeyFormat, and "encapsulateBits"/"decapsulateBits" are not in KeyUsage. The extended surface is named once here
// rather than cast at each call. This widens nothing the browser actually accepts -- a format or algorithm it does not
// know still throws, and the check below reports that as "not offered" instead of pretending it worked.
type PqUsage = KeyUsage | "encapsulateBits" | "decapsulateBits";
interface PqSubtle {
  generateKey(alg: { name: string }, extractable: boolean, usages: PqUsage[]): Promise<unknown>;
  importKey(format: string, data: BufferSource, alg: { name: string },
    extractable: boolean, usages: PqUsage[]): Promise<CryptoKey>;
  sign(alg: { name: string }, key: CryptoKey, data: BufferSource): Promise<ArrayBuffer>;
  verify(alg: { name: string }, key: CryptoKey, signature: BufferSource, data: BufferSource): Promise<boolean>;
  encapsulateBits(alg: { name: string }, key: CryptoKey): Promise<{ ciphertext: ArrayBuffer; sharedKey: ArrayBuffer }>;
  decapsulateBits(alg: { name: string }, key: CryptoKey, ciphertext: BufferSource): Promise<ArrayBuffer>;
}
const pq = (): PqSubtle => crypto.subtle as unknown as PqSubtle;

export interface CrossCheck {
  what: string;
  pass: boolean;
}

export interface AlgorithmResult {
  algorithm: string;
  offered: boolean;
  reason?: string;
  checks: CrossCheck[];
}

export interface SecondImplementationResult {
  secureContext: boolean;
  subtle: boolean;
  results: AlgorithmResult[];
  elapsedMs: number;
}

const bytes = (n: number, salt: number) =>
  Uint8Array.from({ length: n }, (_, i) => (i * 7 + salt * 31 + 3) & 0xff);

const same = (a: Uint8Array, b: Uint8Array) =>
  a.length === b.length && a.every((v, i) => v === b[i]);

/** Does this browser offer the algorithm at all? Returns the reason if not. */
async function offered(name: string, usages: PqUsage[]): Promise<string | null> {
  try {
    await pq().generateKey({ name }, true, usages);
    return null;
  } catch (e) {
    return String((e as Error)?.name ?? e);
  }
}

async function mlDsa65(): Promise<AlgorithmResult> {
  const why = await offered("ML-DSA-65", ["sign", "verify"]);
  if (why) return { algorithm: "ML-DSA-65 (FIPS 204)", offered: false, reason: why, checks: [] };

  const alg = { name: "ML-DSA-65" };
  const checks: CrossCheck[] = [];
  const message = new TextEncoder().encode("the same message through two implementations");

  for (let s = 0; s < 2; s++) {
    const seed = bytes(32, s);
    const keys = ml_dsa65.keygen(seed);

    // The browser builds a key from the same seed and signs with it, and @noble's public key -- derived from that
    // seed alone -- accepts the result. This is the agreement on key generation.
    const theirKey = await pq().importKey("raw-seed", seed, alg, true, ["sign"]);
    const theirSig = new Uint8Array(await pq().sign(alg, theirKey, message));
    checks.push({
      what: `seed ${s}: @noble's key from this seed verifies the browser's signature`,
      pass: ml_dsa65.verify(theirSig, message, keys.publicKey),
    });

    // And the other way: @noble signs, the browser verifies, and refuses a changed byte and a changed message.
    const ourSig = ml_dsa65.sign(message, keys.secretKey);
    const ourPublic = await pq().importKey("raw-public", keys.publicKey, alg, true, ["verify"]);
    checks.push({
      what: `seed ${s}: the browser verifies @noble's signature`,
      pass: await pq().verify(alg, ourPublic, ourSig, message),
    });
    const flipped = Uint8Array.from(ourSig); flipped[0] ^= 1;
    checks.push({
      what: `seed ${s}: the browser rejects it with one byte flipped`,
      pass: (await pq().verify(alg, ourPublic, flipped, message)) === false,
    });
    const changed = Uint8Array.from(message); changed[0] ^= 1;
    checks.push({
      what: `seed ${s}: the browser rejects it against a changed message`,
      pass: (await pq().verify(alg, ourPublic, ourSig, changed)) === false,
    });
  }

  // A control, so a row of passes means something: a key the browser built from a DIFFERENT seed must not verify.
  const other = await pq().importKey("raw-seed", bytes(32, 99), alg, true, ["sign"]);
  const strange = new Uint8Array(await pq().sign(alg, other, message));
  checks.push({
    what: "control: a signature from another seed does not verify under this key",
    pass: ml_dsa65.verify(strange, message, ml_dsa65.keygen(bytes(32, 0)).publicKey) === false,
  });

  return { algorithm: "ML-DSA-65 (FIPS 204)", offered: true, checks };
}

async function mlKem768(): Promise<AlgorithmResult> {
  const why = await offered("ML-KEM-768", ["encapsulateBits", "decapsulateBits"]);
  if (why) return { algorithm: "ML-KEM-768 (FIPS 203)", offered: false, reason: why, checks: [] };

  const alg = { name: "ML-KEM-768" };
  const checks: CrossCheck[] = [];

  for (let s = 0; s < 2; s++) {
    const seed = bytes(64, s);                       // d || z
    const keys = ml_kem768.keygen(seed);
    const ours = ml_kem768.encapsulate(keys.publicKey);
    const theirKey = await pq().importKey("raw-seed", seed, alg, true, ["decapsulateBits"]);

    // The browser opens @noble's ciphertext to @noble's secret.
    const opened = new Uint8Array(await pq().decapsulateBits(alg, theirKey, ours.cipherText));
    checks.push({
      what: `seed ${s}: the browser opens @noble's ciphertext to the same secret`,
      pass: same(opened, ours.sharedSecret),
    });

    // And @noble opens the browser's.
    const theirPublic = await pq().importKey("raw-public", keys.publicKey, alg, true, ["encapsulateBits"]);
    const theirs = await pq().encapsulateBits(alg, theirPublic);
    checks.push({
      what: `seed ${s}: @noble opens the browser's ciphertext to the same secret`,
      pass: same(ml_kem768.decapsulate(new Uint8Array(theirs.ciphertext), keys.secretKey),
        new Uint8Array(theirs.sharedKey)),
    });

    // FIPS 203, 7.3: a damaged ciphertext is rejected implicitly. A different secret, not an error.
    const damaged = Uint8Array.from(ours.cipherText); damaged[0] ^= 1;
    const fromDamaged = new Uint8Array(await pq().decapsulateBits(alg, theirKey, damaged));
    checks.push({
      what: `seed ${s}: one damaged byte gives a different secret, not an error`,
      pass: !same(fromDamaged, ours.sharedSecret) && fromDamaged.length === ours.sharedSecret.length,
    });
  }

  return { algorithm: "ML-KEM-768 (FIPS 203)", offered: true, checks };
}

export async function secondImplementationDemo(): Promise<SecondImplementationResult> {
  const t0 = performance.now();
  const secureContext = typeof isSecureContext === "boolean" ? isSecureContext : false;
  const subtle = Boolean(globalThis.crypto && crypto.subtle);
  if (!secureContext || !subtle) {
    return { secureContext, subtle, results: [], elapsedMs: 0 };
  }
  const results = [await mlDsa65(), await mlKem768()];
  return { secureContext, subtle, results, elapsedMs: Math.round((performance.now() - t0) * 10) / 10 };
}
