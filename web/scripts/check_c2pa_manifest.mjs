// The C2PA tool's manifest store, built and validated through the REAL browser modules (Round 86, batch 24, AI5; the
// owner's choice of 2026-12-02).
//
// WHAT THIS COVERS
//
//   web/src/lib/c2pa/jumbf.ts     JUMBF boxes as C2PA 2.5 section 11.5 uses them
//   web/src/lib/c2pa/manifest.ts  the store (c2pa.actions.v2, c2pa.hash.data, c2pa.claim.v2, the claim signature)
//
// It builds a store for a small asset with a fixed signer and the deterministic variant, and requires: the same bytes
// twice; the structure section 11.5 fixes (a c2pa store holding one c2ma manifest labelled urn:c2pa:<UUID> whose boxes
// are the assertion store, the claim and the claim signature, each with its Table 2 type UUID and label); and a clean
// validation (two hashed URIs matching, the claim signature validated inside the certificate's validity, the data hash
// matching, the credential untrusted and nothing failing). Then each way it must fail, with the status code section 15
// names: the asset changed (assertion.dataHash.mismatch), an assertion changed (assertion.hashedURI.mismatch), the
// claim changed (claimSignature.mismatch), the signature changed (claimSignature.mismatch), a CA certificate as the
// signer (signingCredential.invalid), a time after the certificate (claimSignature.outsideValidity), a COSE algorithm
// that is not ML-DSA (algorithm.unsupported), a box length past its parent (manifest.inaccessible.malformed), and a
// data hash over exclusions the asset does not have (assertion.dataHash.malformed). And the same store embedded in a
// PNG (Appendix A.3.2): a caBX chunk after IHDR and before IDAT, the exclusion the whole chunk, the PNG without it the
// original byte for byte, a changed pixel failing the data hash, a second embedding and a bad CRC refused.
//
// It does NOT show that another C2PA implementation accepts these bytes: that needs a validator such as c2patool,
// which this repository does not yet run (the owner's approval to fetch it is pending). tests/test_r86_c2pa_manifest.py
// reads the store with its own Python code and checks the signature and the certificate with OpenSSL.
//
// --emit=<file> writes one store and its asset for that test.
//
// Run: node web/scripts/check_c2pa_manifest.mjs   (npm run check:c2pa-manifest)

import { execFileSync } from "node:child_process";
import { deflateSync } from "node:zlib";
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

function load() {
  const dir = mkdtempSync(join(tmpdir(), "qsh-c2pa-manifest-"));
  const entry = join(dir, "entry.ts");
  writeFileSync(entry, [
    `export * as man from ${JSON.stringify(join(LIB, "manifest"))};`,
    `export * as jumbf from ${JSON.stringify(join(LIB, "jumbf"))};`,
    `export * as x509 from ${JSON.stringify(join(LIB, "x509"))};`,
    `export * as cbor from ${JSON.stringify(join(LIB, "cbor"))};`,
    `export * as png from ${JSON.stringify(join(LIB, "png"))};`,
    `export * as tool from ${JSON.stringify(join(LIB, "tool"))};`,
    `export * as txt from ${JSON.stringify(join(LIB, "text"))};`,
  ].join("\n") + "\n");
  const out = join(dir, "bundle.mjs");
  execFileSync("npx", ["esbuild", entry, "--bundle", "--format=esm", "--platform=node",
                       `--outfile=${out}`, "--log-level=error"], { cwd: WEB, stdio: "pipe" });
  return { out, dir };
}

const { out, dir } = load();
const { man, jumbf, x509, cbor, png, tool, txt } = await import(`file://${out}`);

const AT = new Date("2026-12-04T00:00:00Z");
const seed = Uint8Array.from({ length: 32 }, (_, i) => (i * 13 + 5) & 0xff);
const cert = x509.c2paSignerCertificate({ name: "ML-DSA-65", seed, commonName: "QSH C2PA test signer", notBefore: new Date("2026-12-03T00:00:00Z"),
                                          notAfter: new Date("2027-12-03T00:00:00Z"), serial: Uint8Array.from({ length: 16 }, (_, i) => i + 1) });
const asset = new TextEncoder().encode("A small asset for the C2PA tool's gate, made by a model.\n");
const input = { asset, digitalSourceType: "trainedAlgorithmicMedia", signer: { name: "ML-DSA-65", seed, certificate: cert },
                generator: { name: "QSH C2PA tool", version: "test" }, manifestUuid: "F9168C5E-CEB2-4FAA-B6BF-329BF39FA1E4",
                instanceId: "xmp:iid:5e7b01fc-4932-4bab-ab32-d4f12a8aa322", deterministic: true };
const codes = (v) => ({ ok: v.success.map((s) => s.code), info: v.informational.map((s) => s.code), bad: v.failure.map((s) => s.code) });

let store;
section("build", () => {
  store = man.buildManifestStore(input);
  check("the same inputs give the same bytes", hex(store) === hex(man.buildManifestStore(input)), "two builds differ");
  const s = jumbf.readSuperbox(store);
  const [manifest] = s.children;
  check("the store is c2pa with one c2ma manifest labelled urn:c2pa:<UUID>",
        s.type === jumbf.JUMBF_TYPE.manifestStore && s.label === "c2pa" && s.children.length === 1
        && manifest.type === jumbf.JUMBF_TYPE.manifest && manifest.label === "urn:c2pa:F9168C5E-CEB2-4FAA-B6BF-329BF39FA1E4", JSON.stringify([s.type, s.label]));
  check("the manifest holds the assertion store, the claim and the claim signature, in that order",
        JSON.stringify(manifest.children.map((c) => [c.type, c.label])) === JSON.stringify([
          [jumbf.JUMBF_TYPE.assertionStore, "c2pa.assertions"], [jumbf.JUMBF_TYPE.claim, "c2pa.claim.v2"], [jumbf.JUMBF_TYPE.claimSignature, "c2pa.signature"]]),
        JSON.stringify(manifest.children.map((c) => c.label)));
  check("every description box sets Requestable and Label Present (section 11.5.3.2)",
        [s, manifest, ...manifest.children, ...manifest.children[0].children].every((b) => (b.toggles & 0x03) === 0x03), "a toggle is missing");
  const claim = cbor.decode(jumbf.cborContent(manifest.children[1]), { deterministic: true });
  check("the claim is c2pa.claim.v2 in deterministic CBOR with its required fields",
        claim instanceof Map && ["instanceID", "claim_generator_info", "signature", "created_assertions"].every((k) => claim.has(k)), "a field is missing");
  const actions = cbor.decode(jumbf.cborContent(manifest.children[0].children[0]), { deterministic: true });
  const first = actions.get("actions")[0];
  check("the first action is c2pa.created with trainedAlgorithmicMedia, and allActionsIncluded is false",
        first.get("action") === "c2pa.created" && first.get("digitalSourceType") === "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
        && actions.get("allActionsIncluded") === false, "other values");
});

section("validate", () => {
  const v = man.validateManifestStore(store, asset, AT);
  const c = codes(v);
  check("a clean store validates", v.valid && c.bad.length === 0, JSON.stringify(c.bad));
  check("its success codes", JSON.stringify(c.ok) === JSON.stringify(["assertion.hashedURI.match", "assertion.hashedURI.match", "claimSignature.validated",
        "claimSignature.insideValidity", "assertion.dataHash.match"]), JSON.stringify(c.ok));
  check("the credential is untrusted and only that", JSON.stringify(c.info) === JSON.stringify(["signingCredential.untrusted"]), JSON.stringify(c.info));
  check("the signer is read back", v.signer?.algorithm === "ML-DSA-65" && v.signer.subject === "QSH C2PA test signer", JSON.stringify(v.signer));
});

section("refusals", () => {
  const expectFail = (label, bytes, assetBytes, code, at = AT) => {
    const v = man.validateManifestStore(bytes, assetBytes, at);
    check(`refuses ${label} with ${code}`, !v.valid && codes(v).bad.includes(code), JSON.stringify(codes(v).bad));
  };
  const flipAt = (bytes, needle, offset = 0) => {
    const i = Buffer.from(bytes).indexOf(Buffer.from(needle));
    if (i < 0) throw new Error(`${hex(needle)} not found`);
    const c = bytes.slice();
    c[i + offset] ^= 0x01;
    return c;
  };
  const changedAsset = asset.slice(); changedAsset[3] ^= 0x01;
  expectFail("a changed asset", store, changedAsset, "assertion.dataHash.mismatch");
  const s = jumbf.readSuperbox(store);
  const [manifest] = s.children;
  const actionsCbor = jumbf.cborContent(manifest.children[0].children[0]);
  expectFail("a changed assertion", flipAt(store, actionsCbor, actionsCbor.length - 3), asset, "assertion.hashedURI.mismatch");
  expectFail("a changed claim", flipAt(store, new TextEncoder().encode("QSH C2PA tool"), 1), asset, "claimSignature.mismatch");
  const sig = jumbf.cborContent(manifest.children[2]);
  expectFail("a changed signature", flipAt(store, sig.subarray(sig.length - 40), 5), asset, "claimSignature.mismatch");
  expectFail("a time after the certificate", store, asset, "claimSignature.outsideValidity", new Date("2028-01-01T00:00:00Z"));
  const caFields = { ...x509.parseCertificate(cert).fields };
  caFields.extensions = [x509.ext.keyUsage([0, 5]), x509.ext.basicConstraints(true)];
  const caCert = x509.signCertificate(caFields, "ML-DSA-65", seed, true);
  expectFail("a CA certificate as the signer", man.buildManifestStore({ ...input, signer: { ...input.signer, certificate: caCert } }), asset, "signingCredential.invalid");
  const sign1 = cbor.decode(sig);
  const [, unprotectedHeader, payload, signatureBytes] = sign1.value;
  const forged = cbor.encode(new cbor.CborTag(18, [cbor.encode(new Map([[1, -7], [33, cert]])), unprotectedHeader, payload, signatureBytes]));
  const T = jumbf.JUMBF_TYPE;
  const es256 = jumbf.superbox(T.manifestStore, "c2pa", jumbf.superbox(T.manifest, manifest.label, manifest.children[0].raw, manifest.children[1].raw,
    jumbf.superbox(T.claimSignature, "c2pa.signature", jumbf.box("cbor", forged))));
  expectFail("a COSE algorithm that is not ML-DSA (ES256, -7)", es256, asset, "algorithm.unsupported");
  const truncated = store.slice(0, store.length - 1);
  expectFail("a box length past its parent", truncated, asset, "manifest.inaccessible.malformed");
  // Section 9.4.2.1 and 16.3.1: no default hash algorithm, and only the ones this reader computes.
  expectFail("a claim and hashed URIs with no hash algorithm anywhere", man.buildManifestStore({ ...input, algOverride: { claim: null } }), asset, "claim.malformed");
  expectFail("a claim naming SHA-384", man.buildManifestStore({ ...input, algOverride: { claim: "sha384" } }), asset, "algorithm.unsupported");
  expectFail("a data hash naming SHA-512", man.buildManifestStore({ ...input, algOverride: { dataHash: "sha512" } }), asset, "algorithm.unsupported");
  const noDhAlg = man.validateManifestStore(man.buildManifestStore({ ...input, algOverride: { dataHash: null } }), asset, AT);
  check("a data hash with no alg takes the claim's", noDhAlg.valid, JSON.stringify(codes(noDhAlg).bad));
  expectFail("a data hash and a claim with no hash algorithm", man.buildManifestStore({ ...input, algOverride: { dataHash: null, claim: null } }), asset, "claim.malformed");
  expectFail("a data hash over exclusions the asset does not have",
             man.buildManifestStore({ ...input, exclusions: [{ start: 2, length: 4 }] }), asset.slice(0, 2), "assertion.dataHash.malformed");
});

// A 2 x 2 RGBA PNG, written here (zlib from node), to embed a store in.
function tinyPng() {
  const chunk = (type, data) => {
    const t = Buffer.from(type, "ascii");
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(png.crc32(t, data));
    return Buffer.concat([len, t, Buffer.from(data), crc]);
  };
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(2, 0); ihdr.writeUInt32BE(2, 4); ihdr[8] = 8; ihdr[9] = 6;
  const raw = Buffer.from([0, 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 0, 255, 255, 128, 128, 128, 255]);
  return new Uint8Array(Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", new Uint8Array(0))]));
}

let pngOut, pngIn;
section("png", () => {
  pngIn = tinyPng();
  check("crc32 of IEND is ae426082 (PNG clause 5.5)", png.crc32(new TextEncoder().encode("IEND")) === 0xae426082, png.crc32(new TextEncoder().encode("IEND")).toString(16));
  const { asset: _a, exclusions: _e, ...rest } = input;
  const r = png.embedInPng(pngIn, rest);
  pngOut = r.png;
  const chunks = png.readChunks(pngOut);
  check("the caBX chunk sits right after IHDR, before IDAT, and every CRC checks",
        JSON.stringify(chunks.map((c) => c.type)) === JSON.stringify(["IHDR", "caBX", "IDAT", "IEND"]), JSON.stringify(chunks.map((c) => c.type)));
  check("the recorded exclusion is the whole caBX chunk", r.exclusion.start === chunks[1].start && r.exclusion.length === chunks[1].size, JSON.stringify(r.exclusion));
  const store = png.storeInPng(pngOut);
  const v = man.validateManifestStore(store, pngOut, AT);
  check("the embedded store validates against the PNG it is in", v.valid && codes(v).ok.includes("assertion.dataHash.match"), JSON.stringify(codes(v).bad));
  const withoutChunk = new Uint8Array([...pngOut.subarray(0, r.exclusion.start), ...pngOut.subarray(r.exclusion.start + r.exclusion.length)]);
  check("without the chunk the PNG is the original, byte for byte", hex(withoutChunk) === hex(pngIn), "differs");
  const idat = chunks[2];
  const changed = pngOut.slice();
  changed[idat.start + 8] ^= 0x01;
  const view = new DataView(changed.buffer);
  view.setUint32(idat.start + 8 + idat.data.length, png.crc32(changed.subarray(idat.start + 4, idat.start + 8), changed.subarray(idat.start + 8, idat.start + 8 + idat.data.length)));
  const vb = man.validateManifestStore(png.storeInPng(changed), changed, AT);
  check("a changed IDAT byte (its CRC fixed) fails the data hash", !vb.valid && codes(vb).bad.includes("assertion.dataHash.mismatch"), JSON.stringify(codes(vb).bad));
  let again = "";
  try { png.embedInPng(pngOut, rest); } catch (err) { again = err.message; }
  check("a PNG that already carries a manifest is refused", /already carries/.test(again), again || "accepted");
  const badCrc = pngIn.slice(); badCrc[pngIn.length - 1] ^= 1;
  let crcMsg = "";
  try { png.readChunks(badCrc); } catch (err) { crcMsg = err.message; }
  check("a chunk whose CRC does not match is refused", /CRC/.test(crcMsg), crcMsg || "accepted");
});

// Unstructured text (Appendix A.8): the appendix's own encoding examples, then a store at the end of a text.
section("text", () => {
  const u8 = (cp) => Buffer.from(String.fromCodePoint(cp), "utf8").toString("hex");
  check("A.8.3.3 Table 13: 0x00, 0x0F, 0x10 and 0xFF as variation selectors and UTF-8",
        [[0x00, 0xfe00, "efb880"], [0x0f, 0xfe0f, "efb88f"], [0x10, 0xe0100, "f3a08480"], [0xff, 0xe01ef, "f3a087af"]]
          .every(([b, cp, h]) => txt.byteToSelector(b) === cp && u8(cp) === h && txt.selectorToByte(cp) === b), "a row differs");
  const magic = Array.from(new TextEncoder().encode("C2PATXT\0"), txt.byteToSelector);
  check("A.8.3.3: the magic C2PATXT\\0 encodes to U+E0133 U+E0122 U+E0140 U+E0131 U+E0144 U+E0148 U+E0144 U+FE00",
        JSON.stringify(magic) === JSON.stringify([0xe0133, 0xe0122, 0xe0140, 0xe0131, 0xe0144, 0xe0148, 0xe0144, 0xfe00]), JSON.stringify(magic.map((x) => x.toString(16))));
  const words = new TextEncoder().encode("A paragraph a model wrote. Cafe\u0301 is written here in its decomposed form.\n");
  const { asset: _a, exclusions: _e, ...rest } = input;
  const r = txt.embedInText(words, rest);
  const found = txt.storeInText(r.text);
  check("the wrapper is read back at the end of the text, with the recorded exclusion",
        found && hex(found.store) === hex(r.store) && found.exclusion.start === words.length && found.exclusion.length === r.exclusion.length, JSON.stringify(found?.exclusion));
  check("A.8.5: the wrapper's UTF-8 length is the deterministic target 3 + (13 + M) x 4 + 6",
        r.exclusion.length === 3 + (13 + r.store.length) * 4 + 6 && r.text.length - words.length === r.exclusion.length, `${r.exclusion.length}`);
  check("without the wrapper the text is the original, byte for byte", hex(r.text.subarray(0, words.length)) === hex(words), "differs");
  const v = man.validateManifestStore(found.store, r.text, AT, { covered: txt.normalisedRemainder });
  check("the embedded store validates against the text it is in", v.valid, JSON.stringify(codes(v).bad));
  const nfc = new TextEncoder().encode(new TextDecoder().decode(words).normalize("NFC"));
  check("the data hash is over the NFC form (A.8.6.2): the decomposed e and acute become one character",
        hex(man.dataHash(nfc)) === hex(cbor.decode(jumbf.cborContent(jumbf.readSuperbox(r.store).children[0].children[0].children[1])).get("hash")) && nfc.length === words.length - 1,
        "another hash");
  const changed = r.text.slice(); changed[2] ^= 0x20;
  const vb = man.validateManifestStore(txt.storeInText(changed).store, changed, AT, { covered: txt.normalisedRemainder });
  check("a changed letter fails the data hash", codes(vb).bad.includes("assertion.dataHash.mismatch"), JSON.stringify(codes(vb).bad));
  const twice = new Uint8Array([...r.text, ...r.text.subarray(words.length)]);
  check("a text with two wrappers is treated as carrying none (A.8.4.1)", txt.findWrappers(twice).length === 2 && txt.storeInText(twice) === null, "read one");
  let again = "";
  try { txt.embedInText(r.text, rest); } catch (err) { again = err.message; }
  check("a text that already carries a manifest is refused", /already carries/.test(again), again || "accepted");
});

// What the page's buttons run (web/src/lib/c2pa/tool.ts), with a fresh hedged key each time as the page signs.
section("tool", () => {
  const signedPng = tool.signFile(pngIn, "picture.png", "digitalCreation");
  check("the page's signer embeds a PNG's manifest and validates it", signedPng.kind.startsWith("embedded") && signedPng.validation.valid
        && signedPng.outputName === "picture.c2pa.png" && signedPng.validation.digitalSourceType.endsWith("/digitalCreation"), JSON.stringify(codes(signedPng.validation)));
  const back = tool.checkFile(signedPng.output, null);
  check("checking the signed PNG reads its caBX and validates", back.where === "the PNG's caBX chunk" && back.validation?.valid, JSON.stringify(back));
  const text = new TextEncoder().encode("notes written by a model\n");
  const signedText = tool.signFile(text, "notes.md", "trainedAlgorithmicMedia");
  check("the page's signer writes a sidecar for a file it does not embed in", signedText.kind.startsWith("sidecar") && signedText.outputName === "notes.c2pa" && signedText.validation.valid,
        JSON.stringify(codes(signedText.validation)));
  const signedTxt = tool.signFile(text, "notes.txt", "trainedAlgorithmicMedia");
  check("the page's signer embeds in a .txt at its end (A.8) and validates it", signedTxt.kind.startsWith("embedded at the end of the text") && signedTxt.outputName === "notes.c2pa.txt"
        && signedTxt.validation.valid, JSON.stringify(codes(signedTxt.validation)));
  const backTxt = tool.checkFile(signedTxt.output, null);
  check("checking the signed text reads its wrapper and validates", backTxt.where === "the wrapper at the end of the text" && backTxt.validation?.valid === true, JSON.stringify(backTxt));
  const sideOk = tool.checkFile(text, signedText.output);
  check("checking a file with its sidecar validates", sideOk.validation?.valid === true, JSON.stringify(sideOk));
  const changedText = text.slice(); changedText[0] ^= 1;
  const sideBad = tool.checkFile(changedText, signedText.output);
  check("checking a changed file with its sidecar fails the data hash", sideBad.validation && codes(sideBad.validation).bad.includes("assertion.dataHash.mismatch"), JSON.stringify(sideBad));
  check("a file with no manifest inside and no sidecar is not checked, and says why", /carries no manifest the tool can find inside it/.test(tool.checkFile(text, null).problem ?? ""), "no reason");
  check("a PNG with no caBX is not checked, and says why", /no caBX/.test(tool.checkFile(pngIn, null).problem ?? ""), "no reason");
  // A JPEG, when the caller hands one over (node writes none; tests/test_r86_c2pa_manifest.py passes one made by Pillow).
  const jpegArg = process.argv.find((a) => a.startsWith("--jpeg="));
  if (jpegArg) {
    const j = new Uint8Array(readFileSync(jpegArg.slice("--jpeg=".length)));
    const sj = tool.signFile(j, "photo.jpg", "trainedAlgorithmicMedia");
    check("the page's signer embeds a JPEG's manifest in APP11 and validates it", sj.kind.includes("JPEG") && sj.validation.valid && sj.outputName === "photo.c2pa.jpg",
          JSON.stringify(codes(sj.validation)));
    const backJ = tool.checkFile(sj.output, null);
    check("checking the signed JPEG reads its APP11 and validates", backJ.where === "the JPEG's APP11 segments" && backJ.validation?.valid === true, JSON.stringify(backJ));
    check("a JPEG with no manifest is not checked, and says why", /no C2PA APP11/.test(tool.checkFile(j, null).problem ?? ""), "no reason");
  }
  const manifestText = new TextDecoder("latin1").decode(signedText.store);
  check("the file's name is not written into the manifest", !manifestText.includes("notes.md") && !manifestText.includes("dc:title"), "it is");
});

const emitArg = process.argv.find((a) => a.startsWith("--emit="));
if (emitArg) {
  section("emit", () => {
    const path = emitArg.slice("--emit=".length);
    writeFileSync(path, JSON.stringify({ store: hex(store), asset: hex(asset), certificate: hex(cert), png: hex(pngOut), pngOriginal: hex(pngIn) }, null, 1));
    check("emit", true, "");
  });
}

rmSync(dir, { recursive: true, force: true });
if (failures.length) {
  console.error(`check:c2pa-manifest FAILED (${failures.length} of ${failures.length + passes.length}):\n  ` + failures.join("\n  "));
  process.exit(1);
}
console.log(`check:c2pa-manifest OK: ${passes.length} checks (the store's structure, a clean validation, and each failure with its status code)`);
