/**
 * The C2PA tool's known answers, run in the visitor's tab (Round 86, batch 24, AI5): RFC 9964 Appendix A.2 for the
 * COSE layer and RFC 9881 Appendix C for the certificate layer, the same cases web/scripts/check_c2pa_cose.mjs and
 * check_c2pa_x509.mjs hold the modules to in the gate. Loaded on click: the two vector files are about 120 KB.
 */
import { akpThumbprint, decodeAkpKey, decodeSign1, publicFromSeed, signSign1, verifySign1 } from "./cose";
import { children, readBitStringBytes, readOid, readOne } from "./der";
import { RFC9881_C, RFC9881_SOURCE } from "./vectors/rfc9881AppendixC";
import { RFC9964_A2, RFC9964_SOURCE } from "./vectors/rfc9964AppendixA2";
import { OID, encodeTbs, parseCertificate, verifyCertificate } from "./x509";

export interface KatCase {
  source: "RFC 9964 A.2" | "RFC 9881 C";
  name: string;
  check: string;
  ok: boolean;
}

export interface KatResult {
  cases: KatCase[];
  passed: number;
  total: number;
  sources: { url: string; sha256: string; retrieved: string }[];
}

const hex = (b: Uint8Array) => Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
const unhex = (s: string) => Uint8Array.from(s.match(/../g)!.map((x) => parseInt(x, 16)));
const unb64 = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

function attempt(cases: KatCase[], source: KatCase["source"], name: string, check: string, f: () => boolean): void {
  let ok = false;
  try {
    ok = f();
  } catch {
    ok = false;
  }
  cases.push({ source, name, check, ok });
}

export function runC2paKnownAnswers(): KatResult {
  const cases: KatCase[] = [];
  for (const e of RFC9964_A2) {
    const s = "RFC 9964 A.2";
    attempt(cases, s, e.name, "public key from the all-zero seed", () => hex(publicFromSeed(e.name, unhex(e.seed))) === e.pub);
    attempt(cases, s, e.name, "COSE_Key kid is its RFC 9679 thumbprint", () => {
      const k = decodeAkpKey(unhex(e.akp));
      return !!k.kid && hex(akpThumbprint(e.alg, k.pub)) === hex(k.kid);
    });
    attempt(cases, s, e.name, "COSE_Sign1 verifies", () => verifySign1(unhex(e.sign1), unhex(e.pub), { expectAlg: e.alg }).ok);
    attempt(cases, s, e.name, "COSE_Sign1 re-made from the seed, byte for byte", () => {
      const msg = decodeSign1(unhex(e.sign1));
      const kid = msg.protectedHeader.get(4) as Uint8Array;
      return hex(signSign1({ name: e.name, seed: unhex(e.seed), payload: msg.payload!, protectedExtra: new Map([[4, kid]]), deterministic: true })) === e.sign1;
    });
  }
  for (const e of RFC9881_C) {
    const s = "RFC 9881 C";
    const spkiKey = () => readBitStringBytes(children(readOne(unb64(e.spki)))[1]);
    attempt(cases, s, e.name, "public key from the seed 000102...1e1f", () => {
      const [, alg, key] = children(readOne(unb64(e.seedPkcs8)));
      if (readOid(children(alg)[0]) !== OID[e.name]) return false;
      return hex(publicFromSeed(e.name, readOne(key.value).value)) === hex(spkiKey());
    });
    attempt(cases, s, e.name, "self-signed certificate verifies", () => {
      const c = parseCertificate(unb64(e.certificate));
      return hex(c.fields.publicKey) === hex(spkiKey()) && verifyCertificate(c, spkiKey());
    });
    attempt(cases, s, e.name, "TBSCertificate re-encoded byte for byte", () => {
      const c = parseCertificate(unb64(e.certificate));
      return hex(encodeTbs(c.fields)) === hex(c.tbsDer);
    });
  }
  const passed = cases.filter((c) => c.ok).length;
  return { cases, passed, total: cases.length, sources: [RFC9964_SOURCE, RFC9881_SOURCE].map((x) => ({ url: x.url, sha256: x.sha256, retrieved: x.retrieved })) };
}
