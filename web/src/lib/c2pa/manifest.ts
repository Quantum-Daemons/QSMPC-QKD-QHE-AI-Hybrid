/**
 * A C2PA 2.5 manifest store signed with ML-DSA, built and validated in the tab (Round 86, batch 24, AI5; the owner's
 * choice of 2026-12-02). Nothing is uploaded and nothing is fetched.
 *
 * What it writes, each from the section of C2PA 2.5 named:
 *   - a manifest store ("c2pa") holding one standard manifest ("c2ma") labelled urn:c2pa:<UUID v4> (section 9.1);
 *   - an assertion store with c2pa.actions.v2, whose first action is c2pa.created with the digitalSourceType the
 *     visitor picks (section 16.4.1.2) and allActionsIncluded false (section 16.4.1.3: the tool did not see how the
 *     file was made), and c2pa.hash.data over the asset's bytes with any exclusions and the zero-filled pad
 *     (section 16.3.1);
 *   - the claim, c2pa.claim.v2 in deterministic CBOR (section 10.1), naming both assertions by hashed URI with SHA-256
 *     (section 9.4.2), its instanceID and the generator;
 *   - the claim signature: a COSE_Sign1_Tagged over the claim's CBOR, the payload detached and nil, external_aad
 *     empty, alg and the x5chain (label 33, the end-entity certificate alone) in the protected bucket (sections 10.3.2.4,
 *     12.3.2 to 12.3.3 and 13.5), signed with ML-DSA (section 12.3.1, RFC 9964).
 *
 * What it checks when it reads a store, with the status codes section 15 names: the active manifest is the last; the
 * claim's assertions resolve and their hashes match (assertion.hashedURI.match or .mismatch); the claim signature
 * verifies over the claim (claimSignature.validated or .mismatch) with an algorithm on the list (algorithm.unsupported
 * otherwise); the certificate meets the signer profile (signingCredential.invalid otherwise) and is inside its validity
 * at the time given (claimSignature.insideValidity or .outsideValidity); the data hash covers the asset
 * (assertion.dataHash.match or .mismatch). It has no trust list, so a credential is always
 * signingCredential.untrusted: a manifest this reads can be valid here, never trusted here (section 13.3).
 */
import { sha256 } from "@noble/hashes/sha2.js";
import { CborError, CborTag, decode, encode, type CborKey, type CborValue } from "./cbor";
import { LABEL, ML_DSA, TAG_COSE_SIGN1, decodeSign1, equalBytes, nameForAlg, sigStructure, type MlDsaName } from "./cose";
import { JUMBF_TYPE, box, cborContent, cborSuperbox, readSuperbox, resolve, superbox, type Superbox } from "./jumbf";
import { checkC2paSignerProfile, nameForOid, parseCertificate, verifyCertificate } from "./x509";

export const LABELS = {
  store: "c2pa",
  assertions: "c2pa.assertions",
  claim: "c2pa.claim.v2",
  signature: "c2pa.signature",
  actions: "c2pa.actions.v2",
  dataHash: "c2pa.hash.data",
} as const;

/** The IPTC digital source types the tool offers for the c2pa.created action (section 16.4.1.4.5). */
export const DIGITAL_SOURCE_TYPES = {
  trainedAlgorithmicMedia: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
  compositeWithTrainedAlgorithmicMedia: "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia",
  algorithmicMedia: "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicMedia",
  digitalCreation: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCreation",
} as const;
export type DigitalSourceType = keyof typeof DIGITAL_SOURCE_TYPES;

export interface Exclusion {
  start: number;
  length: number;
}

export interface BuildInput {
  /**
   * The bytes the data hash covers: the whole file for a sidecar manifest, or the file as it will be with the excluded
   * ranges taken out (for an embedded store, the file as it was before the store went in).
   */
  asset: Uint8Array;
  /** Where, in the file as it will be written, the bytes the hash leaves out sit (recorded, not applied here). */
  exclusions?: Exclusion[];
  digitalSourceType: DigitalSourceType;
  /**
   * The claim signer: an ML-DSA key from its seed, which is what the tool signs with, or (for the gate's classical twin,
   * which an outside C2PA validator can read) any COSE algorithm with a function that signs the Sig_structure.
   */
  signer: { name: MlDsaName; seed: Uint8Array; certificate: Uint8Array } | { coseAlg: number; sign: (toBeSigned: Uint8Array) => Uint8Array; certificate: Uint8Array };
  generator: { name: string; version: string };
  /** A UUID v4, upper case; the manifest's label is urn:c2pa:<this>. */
  manifestUuid: string;
  /** xmp:iid:<UUID v4>, lower case. */
  instanceId: string;
  title?: string;
  /** Zero bytes to put in the data hash's pad, so the store's size can be fixed before the exclusions are known. */
  padBytes?: number;
  /** FIPS 204's deterministic variant, for a reproducible test; the tool signs hedged. */
  deterministic?: boolean;
  /**
   * For the gate's refusal cases only: write another hash algorithm name in the claim or the data hash, or leave the
   * field out (null). The tool never sets it; the hashes are SHA-256 whatever is written.
   */
  algOverride?: { claim?: string | null; dataHash?: string | null };
}

export function newUuidV4(random: Uint8Array = crypto.getRandomValues(new Uint8Array(16))): string {
  const b = random.slice(0, 16);
  b[6] = (b[6] & 0x0f) | 0x40;
  b[8] = (b[8] & 0x3f) | 0x80;
  const h = Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

/** SHA-256 of the asset with the exclusions left out, the ranges in increasing order and not overlapping. */
export function dataHash(asset: Uint8Array, exclusions: Exclusion[] = []): Uint8Array {
  const h = sha256.create();
  let at = 0;
  for (const e of exclusions) {
    if (e.start < at || e.length < 0 || e.start + e.length > asset.length) throw new CborError("exclusions out of order, overlapping or past the asset");
    h.update(asset.subarray(at, e.start));
    at = e.start + e.length;
  }
  h.update(asset.subarray(at));
  return h.digest();
}

const m = (entries: [CborKey, CborValue][]) => new Map<CborKey, CborValue>(entries);

/** The manifest store's bytes. */
export function buildManifestStore(input: BuildInput): Uint8Array {
  const manifestLabel = `urn:c2pa:${input.manifestUuid.toUpperCase()}`;
  const actions = encode(m([
    ["actions", [m([["action", "c2pa.created"], ["digitalSourceType", DIGITAL_SOURCE_TYPES[input.digitalSourceType]]])]],
    ["allActionsIncluded", false],
  ]));
  const algField = (o: string | null | undefined): [CborKey, CborValue][] => (o === null ? [] : [["alg", o ?? "sha256"]]);
  const hashMap: [CborKey, CborValue][] = [
    ...algField(input.algOverride?.dataHash),
    ["hash", dataHash(input.asset)],
    ["name", "the asset's bytes"],
    ["pad", new Uint8Array(input.padBytes ?? 0)],
  ];
  if (input.exclusions?.length) hashMap.push(["exclusions", input.exclusions.map((e) => m([["start", e.start], ["length", e.length]]))]);
  const actionsBox = cborSuperbox(JUMBF_TYPE.cbor, LABELS.actions, actions);
  const hashBox = cborSuperbox(JUMBF_TYPE.cbor, LABELS.dataHash, encode(m(hashMap)));
  const hashed = (b: Uint8Array) => sha256(readSuperbox(b).hashed);
  const claimMap: [CborKey, CborValue][] = [
    ["instanceID", input.instanceId],
    ["claim_generator_info", m([["name", input.generator.name], ["version", input.generator.version]])],
    ["signature", `self#jumbf=${LABELS.signature}`],
    ["created_assertions", [
      m([["url", `self#jumbf=${LABELS.assertions}/${LABELS.actions}`], ["hash", hashed(actionsBox)]]),
      m([["url", `self#jumbf=${LABELS.assertions}/${LABELS.dataHash}`], ["hash", hashed(hashBox)]]),
    ]],
    ...algField(input.algOverride?.claim),
  ];
  if (input.title) claimMap.push(["dc:title", input.title]);
  const claim = encode(m(claimMap));
  const signer = input.signer;
  const alg = "name" in signer ? ML_DSA[signer.name].alg : signer.coseAlg;
  const protectedBytes = encode(m([[LABEL.alg, alg], [LABEL.x5chain, signer.certificate]]));
  const tbs = sigStructure(protectedBytes, new Uint8Array(0), claim);
  let signature: Uint8Array;
  if ("name" in signer) {
    const p = ML_DSA[signer.name];
    const { secretKey } = p.impl.keygen(signer.seed);
    try {
      signature = p.impl.sign(tbs, secretKey, input.deterministic ? { extraEntropy: false } : {});
    } finally {
      secretKey.fill(0);
    }
  } else {
    signature = signer.sign(tbs);
  }
  const sign1 = encode(new CborTag(TAG_COSE_SIGN1, [protectedBytes, new Map(), null, signature]));
  const manifest = superbox(JUMBF_TYPE.manifest, manifestLabel,
    superbox(JUMBF_TYPE.assertionStore, LABELS.assertions, actionsBox, hashBox),
    cborSuperbox(JUMBF_TYPE.claim, LABELS.claim, claim),
    superbox(JUMBF_TYPE.claimSignature, LABELS.signature, box("cbor", sign1)));
  return superbox(JUMBF_TYPE.manifestStore, LABELS.store, manifest);
}

// ---- Reading and validating ------------------------------------------------------------------------------------------

export interface Status {
  code: string;
  /** Which part the code is about. */
  about: string;
  explanation: string;
}

export interface Validation {
  /** No failure code: every check that can pass did (signingCredential.untrusted is informational here). */
  valid: boolean;
  success: Status[];
  informational: Status[];
  failure: Status[];
  manifestLabel?: string;
  claim?: Map<CborKey, CborValue>;
  digitalSourceType?: string;
  signer?: { algorithm: MlDsaName; subject: string; notBefore: Date; notAfter: Date };
}

function fail(v: Validation, code: string, about: string, explanation: string): Validation {
  v.failure.push({ code, about, explanation });
  v.valid = false;
  return v;
}

export interface ValidateOptions {
  /**
   * What the data hash covers, from the asset and the recorded exclusions; by default the bytes without the excluded
   * ranges. Unstructured text (Appendix A.8) normalises what remains to NFC first (web/src/lib/c2pa/text.ts).
   */
  covered?: (asset: Uint8Array, exclusions: Exclusion[]) => Uint8Array;
}

/** Validate a manifest store against the asset's bytes, at time `at` for the certificate's validity. */
export function validateManifestStore(storeBytes: Uint8Array, asset: Uint8Array, at: Date, opts: ValidateOptions = {}): Validation {
  const v: Validation = { valid: true, success: [], informational: [], failure: [] };
  let store: Superbox;
  try {
    store = readSuperbox(storeBytes);
  } catch (e) {
    return fail(v, "manifest.inaccessible.malformed", "the store", (e as Error).message);
  }
  if (store.type !== JUMBF_TYPE.manifestStore || store.label !== LABELS.store) return fail(v, "manifest.invalid", "the store", "not a c2pa manifest store");
  const manifests = store.children.filter((c) => c.type === JUMBF_TYPE.manifest);
  const active = manifests[manifests.length - 1];
  if (!active) return fail(v, "claim.missing", "the store", "no standard manifest");
  v.manifestLabel = active.label;
  const claims = active.children.filter((c) => c.label === LABELS.claim);
  if (claims.length !== 1) return fail(v, claims.length ? "claim.multiple" : "claim.missing", active.label, `${claims.length} claims`);
  let claimBytes: Uint8Array;
  let claim: CborValue;
  try {
    claimBytes = cborContent(claims[0]);
    claim = decode(claimBytes);
  } catch (e) {
    return fail(v, "claim.malformed", LABELS.claim, (e as Error).message);
  }
  if (!(claim instanceof Map)) return fail(v, "claim.malformed", LABELS.claim, "not a map");
  v.claim = claim;
  const created = claim.get("created_assertions");
  if (!Array.isArray(created) || created.length === 0) return fail(v, "claim.malformed", LABELS.claim, "no created_assertions");
  // Section 9.4.2.1: a hashed URI's algorithm is its own "alg", else the claim's; "If no value is present in any of these
  // places, this structure is invalid; there is no default." The data hash follows the same rule (section 16.3.1).
  const claimAlg = claim.get("alg");
  if (claimAlg !== undefined && claimAlg !== "sha256") return fail(v, "algorithm.unsupported", LABELS.claim, `hash algorithm ${String(claimAlg)}; this reader takes sha256`);

  let dataHashMap: Map<CborKey, CborValue> | null = null;
  let actionsSeen = false;
  for (const ref of created) {
    if (!(ref instanceof Map) || typeof ref.get("url") !== "string" || !(ref.get("hash") instanceof Uint8Array)) {
      fail(v, "claim.malformed", LABELS.claim, "a created_assertions entry is not a hashed URI");
      continue;
    }
    const url = ref.get("url") as string;
    const refAlg = ref.get("alg") ?? claimAlg;
    if (refAlg === undefined) {
      fail(v, "claim.malformed", url, "no hash algorithm in the hashed URI or the claim (section 9.4.2.1: there is no default)");
      continue;
    }
    if (refAlg !== "sha256") {
      fail(v, "algorithm.unsupported", url, `hash algorithm ${String(refAlg)}; this reader takes sha256`);
      continue;
    }
    const target = resolve(store, active, url);
    if (!target) {
      fail(v, "assertion.missing", url, "the URI does not resolve to exactly one box");
      continue;
    }
    if (!equalBytes(sha256(target.hashed), ref.get("hash") as Uint8Array)) {
      fail(v, "assertion.hashedURI.mismatch", url, "the assertion's hash differs from the claim's");
      continue;
    }
    v.success.push({ code: "assertion.hashedURI.match", about: url, explanation: "hash matches" });
    let body: CborValue;
    try {
      body = decode(cborContent(target));
    } catch (e) {
      fail(v, target.label === LABELS.dataHash ? "assertion.dataHash.malformed" : "assertion.action.malformed", url, (e as Error).message);
      continue;
    }
    if (target.label === LABELS.dataHash && body instanceof Map) dataHashMap = body;
    if (target.label === LABELS.actions && body instanceof Map && !actionsSeen) {
      actionsSeen = true;
      const first = (body.get("actions") as CborValue[] | undefined)?.[0];
      if (!(first instanceof Map) || first.get("action") !== "c2pa.created" || typeof first.get("digitalSourceType") !== "string") {
        fail(v, "assertion.action.malformed", url, "the first action is not c2pa.created with a digitalSourceType");
      } else v.digitalSourceType = first.get("digitalSourceType") as string;
    }
  }
  if (!dataHashMap) return fail(v, "claim.hardBindings.missing", LABELS.claim, "no c2pa.hash.data among the created assertions");

  // The claim signature.
  const sigBoxes = active.children.filter((c) => c.label === LABELS.signature);
  if (sigBoxes.length !== 1 || claim.get("signature") !== `self#jumbf=${LABELS.signature}`) return fail(v, "claimSignature.missing", active.label, "no claim signature where the claim says");
  let sign1;
  try {
    sign1 = decodeSign1(cborContent(sigBoxes[0]));
  } catch (e) {
    return fail(v, "claimSignature.mismatch", LABELS.signature, `not a COSE_Sign1: ${(e as Error).message}`);
  }
  if (!sign1.tagged || sign1.payload !== null) return fail(v, "claimSignature.mismatch", LABELS.signature, "not a tagged COSE_Sign1 with a detached (nil) payload");
  const name = nameForAlg(sign1.alg);
  if (!name) return fail(v, "algorithm.unsupported", LABELS.signature, `COSE algorithm ${sign1.alg}; this reader takes ML-DSA-44, -65 and -87`);
  const chain = sign1.protectedHeader.get(LABEL.x5chain);
  const leaf = chain instanceof Uint8Array ? chain : Array.isArray(chain) && chain[0] instanceof Uint8Array ? chain[0] : null;
  if (!leaf) return fail(v, "signingCredential.invalid", LABELS.signature, "no x5chain in the protected header");
  let cert;
  try {
    cert = parseCertificate(leaf);
  } catch (e) {
    return fail(v, "signingCredential.invalid", LABELS.signature, (e as Error).message);
  }
  const profile = checkC2paSignerProfile(cert).filter((f) => !f.ok);
  if (profile.length) return fail(v, "signingCredential.invalid", LABELS.signature, profile.map((f) => f.rule).join("; "));
  const keyName = nameForOid(cert.fields.publicKeyAlgorithm);
  if (keyName !== name) return fail(v, "signingCredential.invalid", LABELS.signature, `the certificate's key is ${keyName ?? "not ML-DSA"}, the signature ${name}`);
  const p = ML_DSA[name];
  if (sign1.signature.length !== p.signatureBytes || !p.impl.verify(sign1.signature, sigStructure(sign1.protectedBytes, new Uint8Array(0), claimBytes), cert.fields.publicKey)) {
    return fail(v, "claimSignature.mismatch", LABELS.signature, "the signature does not verify over the claim");
  }
  v.success.push({ code: "claimSignature.validated", about: LABELS.signature, explanation: `${name} signature over the claim verifies` });
  const selfSigned = verifyCertificate(cert, cert.fields.publicKey);
  const inside = at >= cert.fields.notBefore && at <= cert.fields.notAfter;
  if (inside) v.success.push({ code: "claimSignature.insideValidity", about: LABELS.signature, explanation: "inside the certificate's validity" });
  else fail(v, "claimSignature.outsideValidity", LABELS.signature, "outside the certificate's validity");
  v.informational.push({ code: "signingCredential.untrusted", about: LABELS.signature,
    explanation: selfSigned ? "a self-signed certificate no trust list holds" : "no trust list here to chain the certificate to" });
  v.signer = { algorithm: name, subject: cert.fields.subject.map((a) => a.value).join(", "), notBefore: cert.fields.notBefore, notAfter: cert.fields.notAfter };

  // The hard binding.
  const dhAlg = dataHashMap.get("alg") ?? claimAlg;
  if (dhAlg === undefined) return fail(v, "assertion.dataHash.malformed", LABELS.dataHash, "no hash algorithm in the data hash or the claim (section 16.3.1: there is no default)");
  if (dhAlg !== "sha256") return fail(v, "algorithm.unsupported", LABELS.dataHash, `hash algorithm ${String(dhAlg)}; this reader takes sha256`);
  const want = dataHashMap.get("hash");
  const ex = dataHashMap.get("exclusions");
  const exclusions: Exclusion[] = [];
  if (ex !== undefined) {
    if (!Array.isArray(ex)) return fail(v, "assertion.dataHash.malformed", LABELS.dataHash, "exclusions is not an array");
    for (const e of ex) {
      if (!(e instanceof Map) || typeof e.get("start") !== "number" || typeof e.get("length") !== "number") return fail(v, "assertion.dataHash.malformed", LABELS.dataHash, "an exclusion is not {start, length}");
      exclusions.push({ start: e.get("start") as number, length: e.get("length") as number });
    }
  }
  if (!(want instanceof Uint8Array)) return fail(v, "assertion.dataHash.malformed", LABELS.dataHash, "no hash");
  let got: Uint8Array;
  try {
    got = opts.covered ? sha256(opts.covered(asset, exclusions)) : dataHash(asset, exclusions);
  } catch (e) {
    return fail(v, "assertion.dataHash.malformed", LABELS.dataHash, (e as Error).message);
  }
  if (!equalBytes(got, want)) fail(v, "assertion.dataHash.mismatch", LABELS.dataHash, "the asset's bytes do not hash to the recorded value");
  else v.success.push({ code: "assertion.dataHash.match", about: LABELS.dataHash, explanation: "the asset's bytes hash to the recorded value" });
  return v;
}
