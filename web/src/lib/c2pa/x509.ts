/**
 * X.509 certificates with ML-DSA (RFC 9881) for the C2PA tool's signer (Round 86, batch 24, AI5; the owner's choice of
 * 2026-12-02): build a certificate, read one, and check its signature.
 *
 * RFC 9881 fixes the identifiers (id-ml-dsa-44, -65 and -87, 2.16.840.1.101.3.4.3.17 to .19) with their parameters
 * ABSENT in both the signature algorithm and the key's algorithm (sections 2 to 4), the public key as the raw FIPS 204
 * encoding inside the BIT STRING (section 4), and the signature as pure ML-DSA over the DER of the TBSCertificate with
 * the empty context string (section 3). The reader refuses parameters, an inner and outer signature algorithm that
 * differ, a key of the wrong length, issuer or subject unique IDs, and any version but v3.
 *
 * The tool's signer is a fresh key and a self-signed end-entity certificate per file, built to C2PA 2.5's profile
 * (section 13.5.1): v3, keyUsage present and critical with digitalSignature and without keyCertSign, basicConstraints
 * with cA not asserted, an extended key usage of c2pa-kp-claimSigning (1.3.6.1.4.1.62558.2.1) and id-kp-documentSigning
 * (which section 13.4.1 says older validators look for), never anyExtendedKeyUsage, and a subject key identifier. No
 * C2PA trust list holds it, so a validator that uses that list can call a manifest it signs valid at most, not trusted
 * (a validator's own private credential store could still accept it: section 13.5.1.2).
 *
 * `web/scripts/check_c2pa_x509.mjs` holds this module to RFC 9881 Appendix C: each certificate's TBSCertificate is
 * re-encoded from the fields read out of it and must equal the original byte for byte, its public key must be the one
 * the appendix's seed derives, and its signature must verify.
 */
import { sha256 } from "@noble/hashes/sha2.js";
import { ML_DSA, equalBytes, type MlDsaName } from "./cose";
import {
  DerError, bitStringBytes, boolean, children, explicit, expectTag, integer, integerFromMagnitude, namedBits, octetString,
  oid, printableString, readBitStringBytes, readBoolean, readNamedBits, readNonNegativeInteger, readOid, readOne,
  readSmallInteger, readTime, sequence, setOf, time, tlv, utf8String, type Tlv,
} from "./der";

export const OID = {
  "ML-DSA-44": "2.16.840.1.101.3.4.3.17",
  "ML-DSA-65": "2.16.840.1.101.3.4.3.18",
  "ML-DSA-87": "2.16.840.1.101.3.4.3.19",
  commonName: "2.5.4.3",
  organizationName: "2.5.4.10",
  subjectKeyIdentifier: "2.5.29.14",
  keyUsage: "2.5.29.15",
  basicConstraints: "2.5.29.19",
  authorityKeyIdentifier: "2.5.29.35",
  extKeyUsage: "2.5.29.37",
  anyExtendedKeyUsage: "2.5.29.37.0",
  c2paClaimSigning: "1.3.6.1.4.1.62558.2.1",
  documentSigning: "1.3.6.1.5.5.7.3.36",
} as const;

/** keyUsage bit numbers (RFC 5280 section 4.2.1.3). */
export const KEY_USAGE = { digitalSignature: 0, nonRepudiation: 1, keyEncipherment: 2, dataEncipherment: 3, keyAgreement: 4, keyCertSign: 5, cRLSign: 6 } as const;

export function nameForOid(o: string): MlDsaName | null {
  for (const n of ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"] as const) if (OID[n] === o) return n;
  return null;
}

export interface Attribute {
  oid: string;
  /** PrintableString (0x13) or UTF8String (0x0c). */
  type: "printable" | "utf8";
  value: string;
}
/** A distinguished name as a list of single-attribute RDNs, in order. */
export type Name = Attribute[];

export interface Extension {
  oid: string;
  critical: boolean;
  /** The extnValue's content: the DER the OCTET STRING wraps. */
  value: Uint8Array;
}

export function encodeName(name: Name): Uint8Array {
  return sequence(...name.map((a) => setOf(sequence(oid(a.oid), a.type === "printable" ? printableString(a.value) : utf8String(a.value)))));
}

export function encodeExtension(e: Extension): Uint8Array {
  return sequence(oid(e.oid), ...(e.critical ? [boolean(true)] : []), octetString(e.value));
}

export const ext = {
  keyUsage: (bits: number[], critical = true): Extension => ({ oid: OID.keyUsage, critical, value: namedBits(bits) }),
  /** cA FALSE is the DEFAULT, so DER leaves it out (X.690 section 11.5). */
  basicConstraints: (ca: boolean, critical = true): Extension => ({ oid: OID.basicConstraints, critical, value: ca ? sequence(boolean(true)) : sequence() }),
  subjectKeyIdentifier: (keyId: Uint8Array): Extension => ({ oid: OID.subjectKeyIdentifier, critical: false, value: octetString(keyId) }),
  authorityKeyIdentifier: (keyId: Uint8Array): Extension => ({ oid: OID.authorityKeyIdentifier, critical: false, value: sequence(tlv(0x80, keyId)) }),
  extKeyUsage: (oids: string[], critical = false): Extension => ({ oid: OID.extKeyUsage, critical, value: sequence(...oids.map(oid)) }),
};

export interface TbsFields {
  serial: Uint8Array;
  signatureAlgorithm: string;
  issuer: Name;
  notBefore: Date;
  notAfter: Date;
  subject: Name;
  publicKeyAlgorithm: string;
  publicKey: Uint8Array;
  extensions: Extension[];
}

export function encodeTbs(f: TbsFields): Uint8Array {
  return sequence(
    explicit(0, integer(2)),
    integerFromMagnitude(f.serial),
    sequence(oid(f.signatureAlgorithm)),
    encodeName(f.issuer),
    sequence(time(f.notBefore), time(f.notAfter)),
    encodeName(f.subject),
    sequence(sequence(oid(f.publicKeyAlgorithm)), bitStringBytes(f.publicKey)),
    ...(f.extensions.length ? [explicit(3, sequence(...f.extensions.map(encodeExtension)))] : []),
  );
}

export interface ParsedCertificate {
  der: Uint8Array;
  tbsDer: Uint8Array;
  fields: TbsFields;
  outerAlgorithm: string;
  signature: Uint8Array;
}

function readName(t: Tlv): Name {
  expectTag(t, 0x30, "a Name");
  return children(t).map((rdn) => {
    expectTag(rdn, 0x31, "an RDN");
    const atvs = children(rdn);
    if (atvs.length !== 1) throw new DerError("an RDN with more than one attribute, which this reader does not take");
    const [o, v] = children(expectTag(atvs[0], 0x30, "an AttributeTypeAndValue"));
    if (v.tag !== 0x13 && v.tag !== 0x0c) throw new DerError(`an attribute value of tag 0x${v.tag.toString(16)}; this reader takes PrintableString and UTF8String`);
    return { oid: readOid(o), type: v.tag === 0x13 ? "printable" : "utf8", value: new TextDecoder("utf-8", { fatal: true }).decode(v.value) } as Attribute;
  });
}

/** An AlgorithmIdentifier of RFC 9881: the OID alone, parameters absent. */
function readMlDsaAlgorithm(t: Tlv, what: string): string {
  const parts = children(expectTag(t, 0x30, what));
  if (parts.length !== 1) throw new DerError(`${what}: parameters must be absent for ML-DSA (RFC 9881 sections 2 to 4)`);
  const o = readOid(parts[0]);
  if (!nameForOid(o)) throw new DerError(`${what}: ${o} is not an ML-DSA algorithm of RFC 9881`);
  return o;
}

/** Read a certificate (DER), checking the structure RFC 5280 and RFC 9881 fix; the signature is not checked here. */
export function parseCertificate(der: Uint8Array): ParsedCertificate {
  const cert = readOne(der);
  const top = children(expectTag(cert, 0x30, "a Certificate"));
  if (top.length !== 3) throw new DerError("a Certificate is a SEQUENCE of three");
  const [tbsT, algT, sigT] = top;
  const tbs = children(expectTag(tbsT, 0x30, "the TBSCertificate"));
  let i = 0;
  if (tbs[i]?.tag !== 0xa0) throw new DerError("version must be present and v3");
  const ver = children(tbs[i++]);
  if (ver.length !== 1 || readSmallInteger(ver[0]) !== 2) throw new DerError("version must be v3");
  const serial = readNonNegativeInteger(tbs[i++]);
  if (serial.length > 20) throw new DerError("a serial number longer than 20 octets (RFC 5280 section 4.1.2.2)");
  const signatureAlgorithm = readMlDsaAlgorithm(tbs[i++], "the TBSCertificate's signature algorithm");
  const issuer = readName(tbs[i++]);
  const validity = children(expectTag(tbs[i++], 0x30, "the validity"));
  if (validity.length !== 2) throw new DerError("validity is two times");
  const subject = readName(tbs[i++]);
  const spki = children(expectTag(tbs[i++], 0x30, "the SubjectPublicKeyInfo"));
  if (spki.length !== 2) throw new DerError("a SubjectPublicKeyInfo is a SEQUENCE of two");
  const publicKeyAlgorithm = readMlDsaAlgorithm(spki[0], "the public key's algorithm");
  const publicKey = readBitStringBytes(spki[1]);
  const keyName = nameForOid(publicKeyAlgorithm)!;
  if (publicKey.length !== ML_DSA[keyName].publicBytes) throw new DerError(`${keyName}'s public key is ${ML_DSA[keyName].publicBytes} bytes, not ${publicKey.length}`);
  const extensions: Extension[] = [];
  for (; i < tbs.length; i++) {
    const t = tbs[i];
    if (t.tag === 0x81 || t.tag === 0x82 || t.tag === 0xa1 || t.tag === 0xa2) throw new DerError("issuer or subject unique IDs, which C2PA 2.5 section 13.5.1.1 forbids");
    if (t.tag !== 0xa3) throw new DerError(`an unexpected field of tag 0x${t.tag.toString(16)} in the TBSCertificate`);
    const list = children(t);
    if (list.length !== 1) throw new DerError("extensions are one SEQUENCE");
    const seen = new Set<string>();
    for (const e of children(expectTag(list[0], 0x30, "the extensions"))) {
      const parts = children(expectTag(e, 0x30, "an Extension"));
      const eo = readOid(parts[0]);
      if (seen.has(eo)) throw new DerError(`extension ${eo} appears twice (RFC 5280 section 4.2)`);
      seen.add(eo);
      let critical = false;
      let valueT = parts[1];
      if (parts.length === 3) {
        critical = readBoolean(parts[1]);
        if (!critical) throw new DerError("critical FALSE written out, which DER leaves to the DEFAULT");
        valueT = parts[2];
      } else if (parts.length !== 2) throw new DerError("an Extension is two or three items");
      extensions.push({ oid: eo, critical, value: expectTag(valueT, 0x04, "an extnValue").value.slice() });
    }
  }
  const outerAlgorithm = readMlDsaAlgorithm(algT, "the Certificate's signature algorithm");
  if (outerAlgorithm !== signatureAlgorithm) throw new DerError("the signature algorithm inside the TBSCertificate differs from the one outside (RFC 5280 section 4.1.1.2)");
  return {
    der,
    tbsDer: tbsT.raw.slice(),
    fields: { serial, signatureAlgorithm, issuer, notBefore: readTime(validity[0]), notAfter: readTime(validity[1]), subject, publicKeyAlgorithm, publicKey, extensions },
    outerAlgorithm,
    signature: readBitStringBytes(sigT),
  };
}

/** Check a certificate's signature under an issuer's ML-DSA public key (pure, empty context: RFC 9881 section 3). */
export function verifyCertificate(cert: ParsedCertificate, issuerPublicKey: Uint8Array): boolean {
  const name = nameForOid(cert.outerAlgorithm);
  if (!name) return false;
  const p = ML_DSA[name];
  if (cert.signature.length !== p.signatureBytes || issuerPublicKey.length !== p.publicBytes) return false;
  return p.impl.verify(cert.signature, cert.tbsDer, issuerPublicKey);
}

/** A certificate signer: the signature algorithm's OID (parameters absent) and a function that signs the TBSCertificate. */
export interface CertificateSigner {
  oid: string;
  sign: (tbs: Uint8Array) => Uint8Array;
}

/** Sign a TBSCertificate with any signer whose AlgorithmIdentifier has no parameters, and wrap it in a Certificate. */
export function signCertificateWith(fields: TbsFields, signer: CertificateSigner): Uint8Array {
  if (fields.signatureAlgorithm !== signer.oid) throw new DerError("the TBSCertificate names another signature algorithm than the signer's");
  const tbs = encodeTbs(fields);
  return sequence(tbs, sequence(oid(signer.oid)), bitStringBytes(signer.sign(tbs)));
}

/** Sign a TBSCertificate with an ML-DSA key from its seed and wrap it in a Certificate. */
export function signCertificate(fields: TbsFields, issuerName: MlDsaName, issuerSeed: Uint8Array, deterministic = false): Uint8Array {
  return signCertificateWith(fields, {
    oid: OID[issuerName],
    sign: (tbs) => {
      const { secretKey } = ML_DSA[issuerName].impl.keygen(issuerSeed);
      try {
        return ML_DSA[issuerName].impl.sign(tbs, secretKey, deterministic ? { extraEntropy: false } : {});
      } finally {
        secretKey.fill(0);
      }
    },
  });
}

/** RFC 5280 section 4.2.1.2 method 1: SHA-1 of the subjectPublicKey; this tool uses the leftmost 160 bits of SHA-256 instead (RFC 7093 section 2, method 1). */
export function keyIdentifier(publicKey: Uint8Array): Uint8Array {
  return sha256(publicKey).slice(0, 20);
}

export interface SignerOptions {
  name: MlDsaName;
  seed: Uint8Array;
  commonName: string;
  notBefore: Date;
  notAfter: Date;
  /** 1 to 20 bytes; the top bit is cleared so the INTEGER stays positive without a padding byte. */
  serial: Uint8Array;
}

export interface ProfileCertificateOptions {
  /** The key's algorithm OID, which is also the self-signature's (parameters absent). */
  keyOid: string;
  publicKey: Uint8Array;
  sign: (tbs: Uint8Array) => Uint8Array;
  commonName: string;
  notBefore: Date;
  notAfter: Date;
  serial: Uint8Array;
}

/** A self-signed end-entity certificate to C2PA 2.5's claim-signer profile (section 13.5.1), for a key of any algorithm. */
export function c2paProfileCertificate(o: ProfileCertificateOptions): Uint8Array {
  const serial = o.serial.slice();
  if (serial.length < 1 || serial.length > 20) throw new DerError("a serial is 1 to 20 bytes");
  serial[0] &= 0x7f;
  if (serial.every((b) => b === 0)) serial[serial.length - 1] = 1;
  const dn: Name = [{ oid: OID.commonName, type: "utf8", value: o.commonName }];
  return signCertificateWith({
    serial,
    signatureAlgorithm: o.keyOid,
    issuer: dn,
    notBefore: o.notBefore,
    notAfter: o.notAfter,
    subject: dn,
    publicKeyAlgorithm: o.keyOid,
    publicKey: o.publicKey,
    extensions: [
      ext.keyUsage([KEY_USAGE.digitalSignature], true),
      ext.basicConstraints(false, true),
      ext.extKeyUsage([OID.c2paClaimSigning, OID.documentSigning]),
      ext.subjectKeyIdentifier(keyIdentifier(o.publicKey)),
      // C2PA 2.5 section 13.5.1.1 lets a self-signed certificate leave this out, but the C2PA SDK (c2pa-rs's
      // check_certificate_profile) requires it on every signer, and RFC 5280 section 4.2.1.1 allows it on a self-signed
      // one; it names the same key as the subject key identifier.
      ext.authorityKeyIdentifier(keyIdentifier(o.publicKey)),
    ],
  }, { oid: o.keyOid, sign: o.sign });
}

/** A self-signed end-entity certificate to C2PA 2.5's claim-signer profile (section 13.5.1), for an ML-DSA key from its seed. */
export function c2paSignerCertificate(o: SignerOptions): Uint8Array {
  const pub = ML_DSA[o.name].impl.keygen(o.seed).publicKey;
  return c2paProfileCertificate({
    keyOid: OID[o.name],
    publicKey: pub,
    sign: (tbs) => {
      const { secretKey } = ML_DSA[o.name].impl.keygen(o.seed);
      try {
        return ML_DSA[o.name].impl.sign(tbs, secretKey, {});
      } finally {
        secretKey.fill(0);
      }
    },
    commonName: o.commonName,
    notBefore: o.notBefore,
    notAfter: o.notAfter,
    serial: o.serial,
  });
}

export interface ProfileFinding {
  ok: boolean;
  rule: string;
}

/** C2PA 2.5 section 13.5.1.1's claim-signer rules that a single certificate can be checked against, each named. */
export function checkC2paSignerProfile(cert: ParsedCertificate): ProfileFinding[] {
  const f = cert.fields;
  const byOid = new Map(f.extensions.map((e) => [e.oid, e]));
  const out: ProfileFinding[] = [];
  const add = (ok: boolean, rule: string) => out.push({ ok, rule });
  add(nameForOid(cert.outerAlgorithm) !== null, "the signature algorithm is one section 13.5.1.1 lists, with parameters absent for ML-DSA");
  const ku = byOid.get(OID.keyUsage);
  const kuBits = ku ? readNamedBits(readOne(ku.value)) : [];
  add(!!ku, "keyUsage is present");
  add(kuBits.includes(KEY_USAGE.digitalSignature), "keyUsage asserts digitalSignature");
  const bc = byOid.get(OID.basicConstraints);
  let ca = false;
  if (bc) {
    const parts = children(readOne(bc.value));
    ca = parts.length > 0 && parts[0].tag === 0x01 && readBoolean(parts[0]);
  }
  add(!ca, "basicConstraints does not assert cA (only end-entity certificates sign claims)");
  add(!kuBits.includes(KEY_USAGE.keyCertSign), "keyUsage does not assert keyCertSign");
  const eku = byOid.get(OID.extKeyUsage);
  const ekus = eku ? children(readOne(eku.value)).map(readOid) : [];
  add(ekus.length > 0, "extendedKeyUsage is present and non-empty");
  add(!ekus.includes(OID.anyExtendedKeyUsage), "anyExtendedKeyUsage is not present");
  const selfSigned = equalBytes(encodeName(f.issuer), encodeName(f.subject));
  add(selfSigned || byOid.has(OID.authorityKeyIdentifier), "authorityKeyIdentifier is present unless the certificate is self-signed");
  return out;
}

/** The key a certificate carries, with its parameter set. */
export function certificateKey(cert: ParsedCertificate): { name: MlDsaName; publicKey: Uint8Array } {
  return { name: nameForOid(cert.fields.publicKeyAlgorithm)!, publicKey: cert.fields.publicKey };
}

