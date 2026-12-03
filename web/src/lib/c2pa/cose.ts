/**
 * COSE_Sign1 (RFC 9052) with ML-DSA (RFC 9964) for the C2PA tool (Round 86, batch 24, AI5; the owner's choice of
 * 2026-12-02), and the Algorithm Key Pair (AKP) COSE_Key with its RFC 9679 thumbprint.
 *
 * What RFC 9964 fixes, and this module holds to: the algorithms are ML-DSA-44, ML-DSA-65 and ML-DSA-87 as COSE
 * algorithms -48, -49 and -50 (section 8); signing is FIPS 204's Algorithm 2 with the context string EMPTY (section 5),
 * never a pre-hash; the private key is the 32-byte seed and nothing else (section 4); the AKP key carries kty 7, alg and
 * pub, and its thumbprint hashes exactly those three in deterministic CBOR (section 6, RFC 9679 section 3).
 *
 * The signatures are `@noble/post-quantum`'s, the library every other signature on this site uses. Appendix A.2's three
 * examples were made with FIPS 204's deterministic variant (the 32 bytes of signing randomness all zero), and
 * `web/scripts/check_c2pa_cose.mjs` holds this module to all three byte for byte: the public key from the all-zero
 * seed, the thumbprint, the Sig_structure, the signature and the whole tagged COSE_Sign1. The tool itself signs with
 * fresh randomness (the hedged variant) unless asked for the deterministic one.
 */
import { ml_dsa44, ml_dsa65, ml_dsa87 } from "@noble/post-quantum/ml-dsa.js";
import { sha256 } from "@noble/hashes/sha2.js";
import { CborError, CborTag, decode, encode, type CborKey, type CborValue } from "./cbor";

export const ML_DSA = {
  "ML-DSA-44": { alg: -48, impl: ml_dsa44, publicBytes: 1312, signatureBytes: 2420 },
  "ML-DSA-65": { alg: -49, impl: ml_dsa65, publicBytes: 1952, signatureBytes: 3309 },
  "ML-DSA-87": { alg: -50, impl: ml_dsa87, publicBytes: 2592, signatureBytes: 4627 },
} as const;
export type MlDsaName = keyof typeof ML_DSA;

/** COSE header labels (RFC 9052 section 3.1) and the key labels this module reads. */
export const LABEL = { alg: 1, kid: 4, x5chain: 33 } as const;
const KEY = { kty: 1, kid: 2, alg: 3, pub: -1, seed: -2 } as const;
/** RFC 9964 section 8's key type for an Algorithm Key Pair. */
export const KTY_AKP = 7;
/** RFC 9052 section 4.2's tag for a COSE_Sign1. */
export const TAG_COSE_SIGN1 = 18;

export function nameForAlg(alg: number): MlDsaName | null {
  for (const [name, p] of Object.entries(ML_DSA)) if (p.alg === alg) return name as MlDsaName;
  return null;
}

/** The public key FIPS 204's KeyGen derives from a 32-byte seed. */
export function publicFromSeed(name: MlDsaName, seed: Uint8Array): Uint8Array {
  if (seed.length !== 32) throw new CborError(`an ML-DSA seed is 32 bytes, not ${seed.length} (RFC 9964 section 4)`);
  return ML_DSA[name].impl.keygen(seed).publicKey;
}

/** RFC 9679's COSE Key thumbprint of an AKP key: SHA-256 over {1: 7, 3: alg, -1: pub} in deterministic CBOR. */
export function akpThumbprint(alg: number, pub: Uint8Array): Uint8Array {
  return sha256(encode(new Map<CborKey, CborValue>([[KEY.kty, KTY_AKP], [KEY.alg, alg], [KEY.pub, pub]])));
}

export interface AkpKey {
  alg: number;
  name: MlDsaName;
  pub: Uint8Array;
  /** Present only in a private key. */
  seed?: Uint8Array;
  kid?: Uint8Array;
}

/** An AKP COSE_Key, in deterministic CBOR; the seed only when `includeSeed` is set. */
export function encodeAkpKey(key: AkpKey, includeSeed = false): Uint8Array {
  const m = new Map<CborKey, CborValue>([[KEY.kty, KTY_AKP], [KEY.alg, key.alg], [KEY.pub, key.pub]]);
  if (key.kid) m.set(KEY.kid, key.kid);
  if (includeSeed && key.seed) m.set(KEY.seed, key.seed);
  return encode(m);
}

/** Read an AKP COSE_Key and check what RFC 9964 requires of it; a seed, if present, must derive the stated pub. */
export function decodeAkpKey(bytes: Uint8Array): AkpKey {
  const m = decode(bytes);
  if (!(m instanceof Map)) throw new CborError("a COSE_Key is a map");
  if (m.get(KEY.kty) !== KTY_AKP) throw new CborError(`kty is ${String(m.get(KEY.kty))}, not 7 (AKP)`);
  const alg = m.get(KEY.alg);
  if (typeof alg !== "number") throw new CborError("an AKP key must carry alg (RFC 9964 section 3)");
  const name = nameForAlg(alg);
  if (!name) throw new CborError(`alg ${alg} is not one of RFC 9964's ML-DSA algorithms`);
  const pub = m.get(KEY.pub);
  if (!(pub instanceof Uint8Array)) throw new CborError("an AKP key must carry pub as a byte string");
  if (pub.length !== ML_DSA[name].publicBytes) throw new CborError(`${name}'s public key is ${ML_DSA[name].publicBytes} bytes, not ${pub.length}`);
  const out: AkpKey = { alg, name, pub };
  const seed = m.get(KEY.seed);
  if (seed !== undefined) {
    if (!(seed instanceof Uint8Array) || seed.length !== 32) throw new CborError("priv must be the 32-byte seed (RFC 9964 section 4)");
    const derived = publicFromSeed(name, seed);
    if (!equalBytes(derived, pub)) throw new CborError("the seed does not derive the stated public key");
    out.seed = seed;
  }
  const kid = m.get(KEY.kid);
  if (kid !== undefined) {
    if (!(kid instanceof Uint8Array)) throw new CborError("kid must be a byte string");
    out.kid = kid;
  }
  return out;
}

/** RFC 9052 section 4.4's Sig_structure for a COSE_Sign1: ["Signature1", protected, external_aad, payload]. */
export function sigStructure(protectedBytes: Uint8Array, externalAad: Uint8Array, payload: Uint8Array): Uint8Array {
  return encode(["Signature1", protectedBytes, externalAad, payload]);
}

export interface SignOptions {
  name: MlDsaName;
  seed: Uint8Array;
  payload: Uint8Array;
  /** Extra protected header entries beyond alg (kid, x5chain, ...). */
  protectedExtra?: Map<CborKey, CborValue>;
  unprotected?: Map<CborKey, CborValue>;
  externalAad?: Uint8Array;
  /** Leave the payload out of the message (nil), as C2PA's claim signature does. */
  detached?: boolean;
  /** FIPS 204's deterministic variant (all-zero signing randomness), as RFC 9964's examples were made. */
  deterministic?: boolean;
}

/** A tagged COSE_Sign1 signed with ML-DSA. */
export function signSign1(o: SignOptions): Uint8Array {
  const p = ML_DSA[o.name];
  const header = new Map<CborKey, CborValue>([[LABEL.alg, p.alg]]);
  for (const [k, v] of o.protectedExtra ?? []) {
    if (k === LABEL.alg) throw new CborError("alg is set from the parameter set, not passed in");
    header.set(k, v);
  }
  const protectedBytes = encode(header);
  const tbs = sigStructure(protectedBytes, o.externalAad ?? new Uint8Array(0), o.payload);
  const { secretKey } = p.impl.keygen(o.seed);
  const signature = p.impl.sign(tbs, secretKey, o.deterministic ? { extraEntropy: false } : {});
  secretKey.fill(0);
  return encode(new CborTag(TAG_COSE_SIGN1, [protectedBytes, o.unprotected ?? new Map(), o.detached ? null : o.payload, signature]));
}

export interface Sign1 {
  tagged: boolean;
  protectedBytes: Uint8Array;
  protectedHeader: Map<CborKey, CborValue>;
  unprotected: Map<CborKey, CborValue>;
  /** null when the payload is detached. */
  payload: Uint8Array | null;
  signature: Uint8Array;
  alg: number;
  name: MlDsaName | null;
}

/** Read a COSE_Sign1 (tagged or not) without verifying it. */
export function decodeSign1(bytes: Uint8Array): Sign1 {
  let v = decode(bytes);
  let tagged = false;
  if (v instanceof CborTag) {
    if (v.tag !== TAG_COSE_SIGN1) throw new CborError(`tag ${v.tag}, not 18 (COSE_Sign1)`);
    tagged = true;
    v = v.value;
  }
  if (!Array.isArray(v) || v.length !== 4) throw new CborError("a COSE_Sign1 is an array of four");
  const [protectedBytes, unprotected, payload, signature] = v;
  if (!(protectedBytes instanceof Uint8Array)) throw new CborError("the protected header is a byte string");
  const protectedHeader = protectedBytes.length === 0 ? new Map<CborKey, CborValue>() : decode(protectedBytes);
  if (!(protectedHeader instanceof Map)) throw new CborError("the protected header encodes a map");
  if (!(unprotected instanceof Map)) throw new CborError("the unprotected header is a map");
  for (const k of unprotected.keys()) if (protectedHeader.has(k)) throw new CborError(`label ${String(k)} is in both headers (RFC 9052 section 3)`);
  if (!(payload instanceof Uint8Array) && payload !== null) throw new CborError("the payload is a byte string or nil");
  if (!(signature instanceof Uint8Array)) throw new CborError("the signature is a byte string");
  const alg = protectedHeader.get(LABEL.alg);
  if (typeof alg !== "number") throw new CborError("alg must be in the protected header");
  return { tagged, protectedBytes, protectedHeader, unprotected, payload, signature, alg, name: nameForAlg(alg) };
}

export type VerifyResult = { ok: true; name: MlDsaName } | { ok: false; reason: string };

/** Verify a COSE_Sign1 under an ML-DSA public key; a detached payload is passed in. */
export function verifySign1(bytes: Uint8Array, pub: Uint8Array, opts: { externalAad?: Uint8Array; detachedPayload?: Uint8Array; expectAlg?: number } = {}): VerifyResult {
  let s: Sign1;
  try {
    s = decodeSign1(bytes);
  } catch (e) {
    return { ok: false, reason: `not a COSE_Sign1: ${(e as Error).message}` };
  }
  if (!s.name) return { ok: false, reason: `alg ${s.alg} is not an ML-DSA algorithm of RFC 9964` };
  if (opts.expectAlg !== undefined && s.alg !== opts.expectAlg) return { ok: false, reason: `alg ${s.alg}, but the key is for alg ${opts.expectAlg}` };
  const p = ML_DSA[s.name];
  if (pub.length !== p.publicBytes) return { ok: false, reason: `${s.name} needs a ${p.publicBytes}-byte public key, not ${pub.length}` };
  if (s.signature.length !== p.signatureBytes) return { ok: false, reason: `${s.name}'s signature is ${p.signatureBytes} bytes, not ${s.signature.length}` };
  const payload = s.payload ?? opts.detachedPayload;
  if (!payload) return { ok: false, reason: "the payload is detached and none was given" };
  if (s.payload && opts.detachedPayload) return { ok: false, reason: "a payload was given, but the message carries its own" };
  const tbs = sigStructure(s.protectedBytes, opts.externalAad ?? new Uint8Array(0), payload);
  return p.impl.verify(s.signature, tbs, pub) ? { ok: true, name: s.name } : { ok: false, reason: "the signature does not verify" };
}

export function equalBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  let d = 0;
  for (let i = 0; i < a.length; i++) d |= a[i] ^ b[i];
  return d === 0;
}
