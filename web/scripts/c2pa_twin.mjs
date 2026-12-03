// The C2PA tool's classical twin, for an outside C2PA validator (Round 86, batch 24, AI5; the owner's choice of
// 2026-12-02): the same manifest store, built by the same modules (web/src/lib/c2pa/), once with the claim signed with
// ML-DSA-65 as the tool signs and once with Ed25519, which C2PA 2.5 section 12.3.1 also lists and which the C2PA SDKs
// read. A validator that cannot read ML-DSA yet can still read the twin, so the twin is what shows that the JUMBF
// boxes, the claim, the assertions, the hashed URIs, the data hash and the PNG embedding are what C2PA 2.5 says: if it
// calls the Ed25519 twin valid (with only an untrusted signer, since no trust list holds a self-signed certificate),
// the structure the ML-DSA file shares with it is right, and what remains for the ML-DSA file is the algorithm.
//
// Ed25519 is used here only, in a script the build's gate runs, never in the page: the site signs with ML-DSA alone.
//
// Writes into <out>: twin-ed25519.png and twin-mldsa65.png (a store in a caBX chunk), twin-ed25519.txt with
// twin-ed25519.c2pa and twin-mldsa65.txt with twin-mldsa65.c2pa (sidecars), twin-ed25519-embedded.txt and
// twin-mldsa65-embedded.txt (a store at the text's end, Appendix A.8), and with --jpeg three JPEGs (APP11), and checks
// each with this repository's own code first (the ML-DSA ones with the tool's validator; the Ed25519 ones with
// @noble/curves directly).
//
// Run: node web/scripts/c2pa_twin.mjs <out-dir>

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";
import { ed25519 } from "@noble/curves/ed25519.js";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const LIB = join(WEB, "src/lib/c2pa");
const outDir = process.argv[2];
if (!outDir) {
  console.error("usage: node web/scripts/c2pa_twin.mjs <out-dir> [--jpeg=<a JPEG to embed in, too>]");
  process.exit(2);
}
const jpegArg = process.argv.find((a) => a.startsWith("--jpeg="));
mkdirSync(outDir, { recursive: true });

const dir = mkdtempSync(join(tmpdir(), "qsh-c2pa-twin-"));
const entry = join(dir, "entry.ts");
writeFileSync(entry, [
  `export * as man from ${JSON.stringify(join(LIB, "manifest"))};`,
  `export * as png from ${JSON.stringify(join(LIB, "png"))};`,
  `export * as jpeg from ${JSON.stringify(join(LIB, "jpeg"))};`,
  `export * as txt from ${JSON.stringify(join(LIB, "text"))};`,
  `export * as x509 from ${JSON.stringify(join(LIB, "x509"))};`,
  `export * as cose from ${JSON.stringify(join(LIB, "cose"))};`,
  `export * as cbor from ${JSON.stringify(join(LIB, "cbor"))};`,
  `export * as jumbf from ${JSON.stringify(join(LIB, "jumbf"))};`,
].join("\n") + "\n");
const bundle = join(dir, "bundle.mjs");
execFileSync("npx", ["esbuild", entry, "--bundle", "--format=esm", "--platform=node", `--outfile=${bundle}`, "--log-level=error"], { cwd: WEB, stdio: "pipe" });
const { man, png, jpeg, txt, x509, cose, cbor, jumbf } = await import(`file://${bundle}`);
rmSync(dir, { recursive: true, force: true });

const failures = [];
const check = (name, ok, detail = "") => { if (!ok) failures.push(`${name}${detail ? `: ${detail}` : ""}`); };
const ED25519_OID = "1.3.101.112"; // id-Ed25519, RFC 8410 section 3
const EDDSA = -8; // COSE EdDSA (RFC 9053 section 2.2); C2PA 2.5 allows its Ed25519 instance only

const now = new Date(Math.floor(Date.now() / 1000) * 1000);
const validity = { notBefore: new Date(now.getTime() - 60_000), notAfter: new Date(now.getTime() + 30 * 86_400_000) };

function tinyPng() {
  const chunk = (type, data) => {
    const t = Buffer.from(type, "ascii");
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(png.crc32(t, data));
    return Buffer.concat([len, t, Buffer.from(data), crc]);
  };
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(8, 0); ihdr.writeUInt32BE(8, 4); ihdr[8] = 8; ihdr[9] = 2;
  const rows = [];
  for (let y = 0; y < 8; y++) { rows.push(0); for (let x = 0; x < 8; x++) rows.push(x * 32, y * 32, 128); }
  return new Uint8Array(Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(Buffer.from(rows))), chunk("IEND", new Uint8Array(0))]));
}
const text = new TextEncoder().encode("Text written by a model, for the C2PA tool's classical twin.\n");
const common = () => ({
  digitalSourceType: "trainedAlgorithmicMedia",
  generator: { name: "QSH C2PA tool (gate twin)", version: "test" },
  manifestUuid: man.newUuidV4(crypto.getRandomValues(new Uint8Array(16))).toUpperCase(),
  instanceId: `xmp:iid:${man.newUuidV4(crypto.getRandomValues(new Uint8Array(16)))}`,
});

// --- Ed25519 --------------------------------------------------------------------------------------------------------
const edSecret = crypto.getRandomValues(new Uint8Array(32));
const edPublic = ed25519.getPublicKey(edSecret);
const edCert = x509.c2paProfileCertificate({ keyOid: ED25519_OID, publicKey: edPublic, sign: (tbs) => ed25519.sign(tbs, edSecret),
                                             commonName: "QSH C2PA tool, gate twin (Ed25519)", serial: crypto.getRandomValues(new Uint8Array(16)), ...validity });
const edSigner = { coseAlg: EDDSA, certificate: edCert, sign: (tbs) => ed25519.sign(tbs, edSecret) };

/** This repository's own check of an Ed25519 store (the tool's validator reads ML-DSA only). */
function checkEd25519(label, store, file) {
  const s = jumbf.readSuperbox(store);
  const manifest = s.children[s.children.length - 1];
  const claim = jumbf.cborContent(manifest.children.find((c) => c.label === "c2pa.claim.v2"));
  const sign1 = cose.decodeSign1(jumbf.cborContent(manifest.children.find((c) => c.label === "c2pa.signature")));
  check(`${label}: EdDSA in the protected bucket`, sign1.alg === EDDSA && sign1.payload === null);
  check(`${label}: the Ed25519 claim signature verifies`, ed25519.verify(sign1.signature, cose.sigStructure(sign1.protectedBytes, new Uint8Array(0), claim), edPublic, { zip215: false }));
  const certDer = sign1.protectedHeader.get(33);
  check(`${label}: the x5chain is the twin's certificate`, Buffer.compare(Buffer.from(certDer), Buffer.from(edCert)) === 0);
  const hashBox = manifest.children[0].children.find((c) => c.label === "c2pa.hash.data");
  const dh = cbor.decode(jumbf.cborContent(hashBox));
  const ex = (dh.get("exclusions") ?? []).map((e) => ({ start: e.get("start"), length: e.get("length") }));
  const covered = label.endsWith(".txt") ? man.dataHash(txt.normalisedRemainder(file, ex)) : man.dataHash(file, ex);
  check(`${label}: the data hash covers the file`, Buffer.compare(Buffer.from(covered), Buffer.from(dh.get("hash"))) === 0);
}

const pngIn = tinyPng();
const edPng = png.embedInPng(pngIn, { ...common(), signer: edSigner });
checkEd25519("twin-ed25519.png", edPng.store, edPng.png);
writeFileSync(join(outDir, "twin-ed25519.png"), edPng.png);
const edSide = man.buildManifestStore({ ...common(), signer: edSigner, asset: text });
checkEd25519("twin-ed25519.c2pa", edSide, text);
writeFileSync(join(outDir, "twin-ed25519.txt"), text);
writeFileSync(join(outDir, "twin-ed25519.c2pa"), edSide);

// --- ML-DSA-65, as the tool signs -------------------------------------------------------------------------------------
const seed = crypto.getRandomValues(new Uint8Array(32));
const mlCert = x509.c2paSignerCertificate({ name: "ML-DSA-65", seed, commonName: "QSH C2PA tool, gate twin (ML-DSA-65)", serial: crypto.getRandomValues(new Uint8Array(16)), ...validity });
const mlSigner = { name: "ML-DSA-65", seed, certificate: mlCert };
const mlPng = png.embedInPng(pngIn, { ...common(), signer: mlSigner });
check("twin-mldsa65.png validates here", man.validateManifestStore(mlPng.store, mlPng.png, now).valid);
writeFileSync(join(outDir, "twin-mldsa65.png"), mlPng.png);
const mlSide = man.buildManifestStore({ ...common(), signer: mlSigner, asset: text });
check("twin-mldsa65.c2pa validates here", man.validateManifestStore(mlSide, text, now).valid);
writeFileSync(join(outDir, "twin-mldsa65.txt"), text);
writeFileSync(join(outDir, "twin-mldsa65.c2pa"), mlSide);
// --- Text with the store at its end (Appendix A.8) ---------------------------------------------------------------------
const words = new TextEncoder().encode("A paragraph written by a model, with the manifest at its end in variation selectors.\n");
const edText = txt.embedInText(words, { ...common(), signer: edSigner });
checkEd25519("twin-ed25519-embedded.txt", edText.store, edText.text);
writeFileSync(join(outDir, "twin-ed25519-embedded.txt"), edText.text);
const mlText = txt.embedInText(words, { ...common(), signer: mlSigner });
check("twin-mldsa65-embedded.txt validates here", man.validateManifestStore(mlText.store, mlText.text, now, { covered: txt.normalisedRemainder }).valid);
writeFileSync(join(outDir, "twin-mldsa65-embedded.txt"), mlText.text);

// --- A JPEG, when one is given (APP11, Appendix A.3.1) ------------------------------------------------------------------
if (jpegArg) {
  const jpegIn = new Uint8Array(readFileSync(jpegArg.slice("--jpeg=".length)));
  const edJpeg = jpeg.embedInJpeg(jpegIn, { ...common(), signer: edSigner });
  const edBack = jpeg.storeInJpeg(edJpeg.jpeg);
  check("twin-ed25519.jpg: the store reads back from APP11 with the recorded exclusion",
        edBack && Buffer.compare(Buffer.from(edBack.store), Buffer.from(edJpeg.store)) === 0 && edBack.exclusion.start === edJpeg.exclusion.start && edBack.exclusion.length === edJpeg.exclusion.length);
  checkEd25519("twin-ed25519.jpg", edJpeg.store, edJpeg.jpeg);
  writeFileSync(join(outDir, "twin-ed25519.jpg"), edJpeg.jpeg);
  const mlJpeg = jpeg.embedInJpeg(jpegIn, { ...common(), signer: mlSigner });
  const mlBack = jpeg.storeInJpeg(mlJpeg.jpeg);
  check("twin-mldsa65.jpg validates here", mlBack && man.validateManifestStore(mlBack.store, mlJpeg.jpeg, now).valid);
  writeFileSync(join(outDir, "twin-mldsa65.jpg"), mlJpeg.jpeg);
  // A store past one segment's 64,000 bytes (a 70,000-byte pad), so the continuation segments are exercised too.
  const big = jpeg.embedInJpeg(jpegIn, { ...common(), signer: mlSigner, padBytes: 70000 });
  const app11 = jpeg.readSegments(big.jpeg).filter((x) => x.marker === 0xeb);
  const bigBack = jpeg.storeInJpeg(big.jpeg);
  check("twin-mldsa65-two-segments.jpg: two APP11 segments, read back and validated",
        app11.length === 2 && bigBack && Buffer.compare(Buffer.from(bigBack.store), Buffer.from(big.store)) === 0 && man.validateManifestStore(bigBack.store, big.jpeg, now).valid,
        `${app11.length} segments`);
  writeFileSync(join(outDir, "twin-mldsa65-two-segments.jpg"), big.jpeg);
}
edSecret.fill(0);
seed.fill(0);

if (failures.length) {
  console.error(`c2pa-twin FAILED:\n  ${failures.join("\n  ")}`);
  process.exit(1);
}
console.log(`c2pa-twin OK: wrote twin-ed25519.png, twin-ed25519.txt/.c2pa, twin-mldsa65.png, twin-mldsa65.txt/.c2pa and the two *-embedded.txt${jpegArg ? ", twin-ed25519.jpg, twin-mldsa65.jpg and twin-mldsa65-two-segments.jpg" : ""} to ${outDir}, each checked here first`);
