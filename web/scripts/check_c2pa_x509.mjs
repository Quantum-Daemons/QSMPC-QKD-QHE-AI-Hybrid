// The C2PA tool's X.509 layer against RFC 9881's Appendix C, run through the REAL browser modules (Round 86, batch 24,
// AI5; the owner's choice of 2026-12-02).
//
// WHAT THIS COVERS
//
//   web/src/lib/c2pa/der.ts    the DER writer and the strict reader
//   web/src/lib/c2pa/x509.ts   certificates with ML-DSA (RFC 9881): build, read, verify, and C2PA 2.5's signer profile
//
// For each of the appendix's three parameter sets: the seed read out of the seed-only private key derives the public
// key the appendix prints; the self-signed certificate carries that key, its signature verifies, and its
// TBSCertificate, re-encoded by this module's writer from the fields its reader took out, equals the original byte for
// byte (so the writer's names, times, INTEGERs, named bits and extensions are RFC 9881's own encodings). The appendix's
// certificates are CA certificates, so C2PA's claim-signer profile must flag exactly cA, keyCertSign and the missing
// extended key usage on them, and pass the signer certificate this module builds. Then what must be refused: a flipped signature bit, parameters on
// an ML-DSA algorithm, inner and outer algorithms that differ, bytes after the certificate, a non-minimal length,
// critical FALSE written out, a repeated extension, a public key of the wrong length, and a version-1 certificate.
//
// AND THAT IT CAN FAIL
//
// `--corrupt=<family>` (or QSH_C2PA_X509_CORRUPT=<family>) flips one byte of one EXPECTED value of the ML-DSA-65
// example in memory before anything runs; families are seed, spki and cert. tests/test_r86_c2pa_x509.py runs each.
//
// TWO MORE MODES, FOR THE PYTHON SIDE (OpenSSL through cryptography, a second implementation)
//
//   --emit=<file>     write a C2PA signer certificate per parameter set for OpenSSL to read and verify
//   --foreign=<file>  read and verify certificates another implementation made
//
// Run: node web/scripts/check_c2pa_x509.mjs   (npm run check:c2pa-x509)

import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const LIB = join(WEB, "src/lib/c2pa");
const failures = [];
const passes = [];
const check = (name, ok, detail) => { (ok ? passes : failures).push(ok ? name : `${name}: ${detail}`); };
const section = (name, body) => {
  try { body(); } catch (err) { failures.push(`${name}: threw ${err?.message ?? err}`); }
};
const hex = (u8) => Buffer.from(u8).toString("hex");
const b64 = (s) => Uint8Array.from(Buffer.from(s, "base64"));
const arg = (name) => {
  const a = process.argv.find((x) => x.startsWith(`--${name}=`));
  return a ? a.slice(name.length + 3) : undefined;
};

function load() {
  const dir = mkdtempSync(join(tmpdir(), "qsh-c2pa-x509-"));
  const entry = join(dir, "entry.ts");
  writeFileSync(entry, [
    `export * as der from ${JSON.stringify(join(LIB, "der"))};`,
    `export * as x509 from ${JSON.stringify(join(LIB, "x509"))};`,
    `export * as cose from ${JSON.stringify(join(LIB, "cose"))};`,
    `export * as vec from ${JSON.stringify(join(LIB, "vectors/rfc9881AppendixC"))};`,
  ].join("\n") + "\n");
  const out = join(dir, "bundle.mjs");
  execFileSync("npx", ["esbuild", entry, "--bundle", "--format=esm", "--platform=node",
                       `--outfile=${out}`, "--log-level=error"], { cwd: WEB, stdio: "pipe" });
  return { out, dir };
}

const { out, dir } = load();
const { der, x509, cose, vec } = await import(`file://${out}`);
const examples = vec.RFC9881_C.map((e) => ({ ...e }));

const FAMILIES = { seed: "seedPkcs8", spki: "spki", cert: "certificate" };
const corrupt = arg("corrupt") ?? process.env.QSH_C2PA_X509_CORRUPT;
if (corrupt !== undefined) {
  const field = FAMILIES[corrupt];
  if (!field) {
    console.error(`check:c2pa-x509: unknown corruption family ${JSON.stringify(corrupt)}; known: ${Object.keys(FAMILIES).join(", ")}`);
    process.exit(2);
  }
  const e = examples.find((x) => x.name === "ML-DSA-65");
  const b = b64(e[field]);
  const at = corrupt === "seed" ? b.length - 5 : b.length - 40; // inside the seed, the key, the signature
  b[at] ^= 0x01;
  e[field] = Buffer.from(b).toString("base64");
  console.error(`check:c2pa-x509 NEGATIVE CONTROL: flipped byte ${at} of the ML-DSA-65 example's ${field}; this run must FAIL`);
}

section("provenance", () => {
  const s = vec.RFC9881_SOURCE;
  check("provenance", s.url === "https://www.rfc-editor.org/rfc/rfc9881.txt" && /^[0-9a-f]{64}$/.test(s.sha256)
        && /^\d{4}-\d{2}-\d{2}$/.test(s.retrieved) && examples.map((e) => e.name).join() === "ML-DSA-44,ML-DSA-65,ML-DSA-87",
        "the RFC's URL, SHA-256, retrieval date and the three parameter sets");
});

/** The seed inside a seed-only OneAsymmetricKey: SEQUENCE { INTEGER 0, SEQUENCE { OID }, OCTET STRING { [0] seed } }. */
function seedOf(pkcs8, name) {
  const [v, alg, key] = der.children(der.readOne(pkcs8));
  if (der.readSmallInteger(v) !== 0) throw new Error("version is not 0");
  const [o] = der.children(alg);
  if (der.readOid(o) !== x509.OID[name]) throw new Error(`the algorithm is ${der.readOid(o)}`);
  const inner = der.readOne(der.expectTag(key, 0x04, "privateKey").value);
  if (inner.tag !== 0x80 || inner.value.length !== 32) throw new Error("not the [0] 32-byte seed form");
  return inner.value.slice();
}
function keyOfSpki(spki) {
  const [alg, bits] = der.children(der.readOne(spki));
  const parts = der.children(alg);
  return { oid: der.readOid(parts[0]), params: parts.length > 1, key: der.readBitStringBytes(bits) };
}

for (const e of examples) {
  const n = e.name;
  section(`${n} keys`, () => {
    const seed = seedOf(b64(e.seedPkcs8), n);
    check(`${n} seed is 000102...1e1f`, hex(seed) === "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", hex(seed));
    const pub = cose.publicFromSeed(n, seed);
    const spki = keyOfSpki(b64(e.spki));
    check(`${n} public key from the seed`, spki.oid === x509.OID[n] && !spki.params && hex(pub) === hex(spki.key),
          `derived ${hex(pub).slice(0, 16)}..., the appendix ${hex(spki.key).slice(0, 16)}...`);
  });
  section(`${n} certificate`, () => {
    const certDer = b64(e.certificate);
    const c = x509.parseCertificate(certDer);
    const spki = keyOfSpki(b64(e.spki));
    check(`${n} certificate carries the appendix's key`, hex(c.fields.publicKey) === hex(spki.key) && c.fields.publicKeyAlgorithm === x509.OID[n], "another key");
    check(`${n} self-signed`, hex(x509.encodeName(c.fields.issuer)) === hex(x509.encodeName(c.fields.subject))
          && c.fields.issuer.map((a) => a.value).join("/") === "IETF/LAMPS WG", "issuer and subject differ");
    check(`${n} signature verifies`, x509.verifyCertificate(c, spki.key), "it does not");
    const tbs = x509.encodeTbs(c.fields);
    check(`${n} TBSCertificate re-encoded byte for byte`, hex(tbs) === hex(c.tbsDer), `${tbs.length} bytes written, ${c.tbsDer.length} in the appendix`);
    const whole = der.sequence(tbs, der.sequence(der.oid(c.outerAlgorithm)), der.bitStringBytes(c.signature));
    check(`${n} Certificate re-encoded byte for byte`, hex(whole) === hex(certDer), "differs");
    const ku = c.fields.extensions.find((x) => x.oid === x509.OID.keyUsage);
    check(`${n} keyUsage reads as digitalSignature, keyCertSign and cRLSign, critical`,
          ku && ku.critical && JSON.stringify(der.readNamedBits(der.readOne(ku.value))) === "[0,5,6]", "other bits");
    const failed = x509.checkC2paSignerProfile(c).filter((f) => !f.ok).map((f) => f.rule);
    check(`${n} C2PA's signer profile flags the appendix's CA certificate for cA, keyCertSign and the missing EKU, and nothing else`,
          failed.length === 3 && failed.some((r) => /cA/.test(r)) && failed.some((r) => /keyCertSign/.test(r)) && failed.some((r) => /extendedKeyUsage/.test(r)),
          JSON.stringify(failed));
  });
}

section("signer certificate", () => {
  for (const name of ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]) {
    const seed = Uint8Array.from({ length: 32 }, (_, i) => (i * 7 + name.length) & 0xff);
    const certDer = x509.c2paSignerCertificate({ name, seed, commonName: "QSH C2PA test signer", notBefore: new Date("2026-12-03T00:00:00Z"),
                                                  notAfter: new Date("2027-12-03T00:00:00Z"), serial: Uint8Array.from({ length: 16 }, (_, i) => 0xf0 ^ i) });
    const c = x509.parseCertificate(certDer);
    const pub = cose.publicFromSeed(name, seed);
    check(`${name} signer certificate verifies under its own key`, x509.verifyCertificate(c, pub) && hex(c.fields.publicKey) === hex(pub), "it does not");
    const failed = x509.checkC2paSignerProfile(c).filter((f) => !f.ok);
    check(`${name} signer certificate meets C2PA's signer profile`, failed.length === 0, JSON.stringify(failed));
    check(`${name} signer certificate re-encodes byte for byte`, hex(x509.encodeTbs(c.fields)) === hex(c.tbsDer), "differs");
    const eku = c.fields.extensions.find((x) => x.oid === x509.OID.extKeyUsage);
    check(`${name} EKU is c2pa-kp-claimSigning and documentSigning`,
          JSON.stringify(der.children(der.readOne(eku.value)).map(der.readOid)) === JSON.stringify([x509.OID.c2paClaimSigning, x509.OID.documentSigning]), "other EKUs");
    check(`${name} serial positive`, (c.fields.serial[0] & 0x80) === 0, "top bit set");
  }
  check("time 2049 is UTCTime, 2050 GeneralizedTime", hex(der.time(new Date("2049-12-31T23:59:59Z"))) === "170d3439313233313233353935395a"
        && hex(der.time(new Date("2050-01-01T00:00:00Z"))) === "180f32303530303130313030303030305a", "the RFC 5280 boundary");
  check("keyUsage digitalSignature alone is 03 02 07 80", hex(der.namedBits([0])) === "03020780", hex(der.namedBits([0])));
  check("INTEGER 128 is 02 02 00 80", hex(der.integer(128)) === "02020080", hex(der.integer(128)));
  // The expected bytes are OpenSSL's (`openssl asn1parse -genstr OID:1.3.6.1.4.1.62558.2.1`), not a hand encoding.
  check("OID 1.3.6.1.4.1.62558.2.1", hex(der.oid("1.3.6.1.4.1.62558.2.1")) === "060a2b0601040183e85e0201", hex(der.oid("1.3.6.1.4.1.62558.2.1")));
});

section("refusals", () => {
  const e = examples.find((x) => x.name === "ML-DSA-65");
  const good = b64(e.certificate);
  const pub = keyOfSpki(b64(e.spki)).key;
  const parsed = x509.parseCertificate(good);
  const refuse = (label, bytes, pattern) => {
    let msg = "";
    try { x509.parseCertificate(bytes); } catch (err) { msg = err.message; }
    check(`x509 refuses ${label}`, pattern.test(msg), msg ? `refused for another reason: ${msg}` : "accepted");
  };
  const flipped = good.slice(); flipped[flipped.length - 50] ^= 1;
  check("x509 refuses a flipped signature bit", !x509.verifyCertificate(x509.parseCertificate(flipped), pub), "verified");
  const tbsWith = (f) => x509.encodeTbs({ ...parsed.fields, ...f });
  const wrap = (tbs, algDer = der.sequence(der.oid(parsed.outerAlgorithm))) => der.sequence(tbs, algDer, der.bitStringBytes(parsed.signature));
  refuse("parameters on an ML-DSA algorithm", wrap(parsed.tbsDer, der.sequence(der.oid(parsed.outerAlgorithm), der.nullValue())), /parameters must be absent/);
  refuse("inner and outer algorithms that differ", wrap(parsed.tbsDer, der.sequence(der.oid(x509.OID["ML-DSA-87"]))), /differs/);
  const trailing = new Uint8Array(good.length + 1); trailing.set(good);
  refuse("bytes after the certificate", trailing, /left after/);
  const nonMinimal = Uint8Array.of(0x30, 0x81, 0x03, 0x02, 0x01, 0x00);
  let nm = "";
  try { der.readOne(nonMinimal); } catch (err) { nm = err.message; }
  check("der refuses a long-form length below 128", /below 128/.test(nm), nm || "accepted");
  const critFalse = der.sequence(der.oid(x509.OID.keyUsage), der.boolean(false), der.octetString(der.namedBits([0])));
  const ext3 = (exts) => {
    const t = der.readOne(parsed.tbsDer);
    const kids = der.children(t);
    return der.sequence(...kids.slice(0, 7).map((k) => k.raw), der.explicit(3, der.sequence(...exts)));
  };
  refuse("critical FALSE written out", wrap(ext3([critFalse])), /DEFAULT/);
  const ku = x509.encodeExtension(x509.ext.keyUsage([0]));
  refuse("a repeated extension", wrap(ext3([ku, ku])), /twice/);
  refuse("a public key of the wrong length", wrap(tbsWith({ publicKey: parsed.fields.publicKey.slice(1) })), /bytes, not/);
  const v1 = der.sequence(...der.children(der.readOne(parsed.tbsDer)).slice(1).map((k) => k.raw));
  refuse("a version-1 certificate", wrap(v1), /v3/);
});

const emit = arg("emit");
if (emit) {
  section("emit", () => {
    const cases = ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"].map((name) => {
      const seed = crypto.getRandomValues(new Uint8Array(32));
      const certDer = x509.c2paSignerCertificate({ name, seed, commonName: "QSH C2PA test signer", notBefore: new Date("2026-12-03T00:00:00Z"),
                                                    notAfter: new Date("2027-12-03T00:00:00Z"), serial: crypto.getRandomValues(new Uint8Array(16)) });
      seed.fill(0);
      return { name, certificate: hex(certDer) };
    });
    writeFileSync(emit, JSON.stringify(cases, null, 1));
    check("emit", cases.length === 3, "three");
  });
}
const foreign = arg("foreign");
if (foreign) {
  section("foreign", () => {
    const cases = JSON.parse(readFileSync(foreign, "utf8"));
    check("foreign cases present", Array.isArray(cases) && cases.length > 0, "none");
    for (const c of cases) {
      let ok = false, why = "";
      try {
        const p = x509.parseCertificate(Uint8Array.from(Buffer.from(c.certificate, "hex")));
        ok = x509.verifyCertificate(p, p.fields.publicKey) && x509.nameForOid(p.outerAlgorithm) === c.name;
      } catch (err) { why = err.message; }
      check(`foreign ${c.label}`, ok === c.expect, ok ? "verified, but must not" : `not verified (${why || "signature"}), but must`);
    }
  });
}

rmSync(dir, { recursive: true, force: true });
if (failures.length) {
  console.error(`check:c2pa-x509 FAILED (${failures.length} of ${failures.length + passes.length}):\n  ` + failures.join("\n  "));
  process.exit(1);
}
console.log(`check:c2pa-x509 OK: ${passes.length} checks (RFC 9881 Appendix C's keys and certificates byte for byte, C2PA's signer profile, the refusals)`);
