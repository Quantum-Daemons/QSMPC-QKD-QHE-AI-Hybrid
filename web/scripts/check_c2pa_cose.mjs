// The C2PA tool's COSE layer against RFC 9964's Appendix A.2, run through the REAL browser modules (Round 86, batch 24,
// AI5; the owner's choice of 2026-12-02).
//
// WHAT THIS COVERS
//
//   web/src/lib/c2pa/cbor.ts   the deterministic CBOR writer and the strict reader
//   web/src/lib/c2pa/cose.ts   the AKP COSE_Key and its RFC 9679 thumbprint, and COSE_Sign1 with ML-DSA-44/65/87
//
// For each of the appendix's three examples (ML-DSA-44, -65 and -87 from the all-zero seed): the public key the seed
// derives, the thumbprint that is the key's kid, the key's fields, the COSE_Sign1's headers, payload and signature, the
// Sig_structure, verification, and a fresh deterministic signature that must equal the appendix's COSE_Sign1 byte for
// byte. Then what must be refused: a flipped bit in the signature, the payload or the protected header, a signature of
// the wrong length, an algorithm that does not match the key, and the malformed CBOR a reader must not accept.
//
// The same bundle, the same comparisons: this script drives the module functions with the stored inputs and compares
// their outputs to the stored answers itself, so a module that compared a value with itself could not pass.
//
// AND THAT IT CAN FAIL
//
// `--corrupt=<family>` (or QSH_C2PA_CORRUPT=<family>) flips one byte of one EXPECTED value of the ML-DSA-65 example in
// memory before anything runs; families are pub, akp, tbs, sig and sign1. The check must then exit non-zero and name the
// case. tests/test_r86_c2pa_cose.py runs every family.
//
// TWO MORE MODES, FOR THE PYTHON SIDE (OpenSSL through cryptography, a second implementation)
//
//   --emit=<file>     write one fresh, hedged COSE_Sign1 per parameter set (random seeds) for the test to verify
//   --foreign=<file>  verify COSE_Sign1 messages another implementation made; each says whether it must verify
//
// Run: node web/scripts/check_c2pa_cose.mjs   (npm run check:c2pa)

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
const unhex = (s) => Uint8Array.from(Buffer.from(s, "hex"));
const arg = (name) => {
  const a = process.argv.find((x) => x.startsWith(`--${name}=`));
  return a ? a.slice(name.length + 3) : undefined;
};

function load() {
  const dir = mkdtempSync(join(tmpdir(), "qsh-c2pa-cose-"));
  const entry = join(dir, "entry.ts");
  writeFileSync(entry, [
    `export * as cbor from ${JSON.stringify(join(LIB, "cbor"))};`,
    `export * as cose from ${JSON.stringify(join(LIB, "cose"))};`,
    `export * as vec from ${JSON.stringify(join(LIB, "vectors/rfc9964AppendixA2"))};`,
  ].join("\n") + "\n");
  const out = join(dir, "bundle.mjs");
  execFileSync("npx", ["esbuild", entry, "--bundle", "--format=esm", "--platform=node",
                       `--outfile=${out}`, "--log-level=error"], { cwd: WEB, stdio: "pipe" });
  return { out, dir };
}

const { out, dir } = load();
const { cbor, cose, vec } = await import(`file://${out}`);
const examples = vec.RFC9964_A2.map((e) => ({ ...e }));

// -------------------------------------------------------------------------------------------------
// The negative control: one byte of one expected value of the ML-DSA-65 example, flipped in memory.
// -------------------------------------------------------------------------------------------------
const FAMILIES = { pub: "pub", akp: "akp", tbs: "toBeSigned", sig: "signature", sign1: "sign1" };
const corrupt = arg("corrupt") ?? process.env.QSH_C2PA_CORRUPT;
if (corrupt !== undefined) {
  const field = FAMILIES[corrupt];
  if (!field) {
    console.error(`check:c2pa: unknown corruption family ${JSON.stringify(corrupt)}; known: ${Object.keys(FAMILIES).join(", ")}`);
    process.exit(2);
  }
  const e = examples.find((x) => x.name === "ML-DSA-65");
  const b = unhex(e[field]);
  const at = Math.floor(b.length / 2);
  b[at] ^= 0x01;
  e[field] = hex(b);
  console.error(`check:c2pa NEGATIVE CONTROL: flipped byte ${at} of the ML-DSA-65 example's ${field}; this run must FAIL`);
}

// -------------------------------------------------------------------------------------------------
// 1. Provenance.
// -------------------------------------------------------------------------------------------------
section("provenance", () => {
  const s = vec.RFC9964_SOURCE;
  check("provenance", s.url === "https://www.rfc-editor.org/rfc/rfc9964.txt" && /^[0-9a-f]{64}$/.test(s.sha256)
        && /^\d{4}-\d{2}-\d{2}$/.test(s.retrieved) && examples.length === 3
        && JSON.stringify(examples.map((e) => [e.name, e.alg])) === JSON.stringify([["ML-DSA-44", -48], ["ML-DSA-65", -49], ["ML-DSA-87", -50]]),
        "the RFC's URL, SHA-256, retrieval date and the three parameter sets with their COSE algorithms");
});

// -------------------------------------------------------------------------------------------------
// 2. Each of the appendix's examples, through the module.
// -------------------------------------------------------------------------------------------------
const PAYLOAD = "hello post quantum signatures";
for (const e of examples) {
  const n = e.name;
  section(`${n} keys`, () => {
    const seed = unhex(e.seed);
    const pub = cose.publicFromSeed(n, seed);
    check(`${n} public key from the all-zero seed`, hex(pub) === e.pub, `derived ${hex(pub).slice(0, 16)}..., expected ${e.pub.slice(0, 16)}...`);
    const key = cose.decodeAkpKey(unhex(e.akp));
    check(`${n} COSE_Key fields`, key.alg === e.alg && key.name === n && hex(key.pub) === e.pub && key.seed && hex(key.seed) === e.seed,
          "kty 7, alg, pub and the 32-byte seed as the appendix prints them");
    const thumb = cose.akpThumbprint(e.alg, unhex(e.pub));
    check(`${n} thumbprint is the kid`, key.kid !== undefined && hex(thumb) === hex(key.kid), `thumbprint ${hex(thumb)}, kid ${key.kid ? hex(key.kid) : "absent"}`);
    let refused = "";
    try { cbor.decode(unhex(e.akp), { deterministic: true }); } catch (err) { refused = err.message; }
    check(`${n} the appendix's COSE_Key is not in deterministic key order`, /out of deterministic order/.test(refused),
          "the appendix writes kid (2) before kty (1); the strict reader should say so");
    const again = cose.decodeAkpKey(cose.encodeAkpKey(key, true));
    check(`${n} COSE_Key round trip`, again.alg === key.alg && hex(again.pub) === hex(key.pub) && hex(again.seed) === hex(key.seed) && hex(again.kid) === hex(key.kid),
          "written in deterministic order and read back, the same fields");
  });
  section(`${n} COSE_Sign1`, () => {
    const msg = unhex(e.sign1);
    const s = cose.decodeSign1(msg);
    const kid = cose.decodeAkpKey(unhex(e.akp)).kid;
    check(`${n} COSE_Sign1 structure`, s.tagged && s.alg === e.alg && s.name === n && s.unprotected.size === 0
          && s.protectedHeader.size === 2 && hex(s.protectedHeader.get(4)) === hex(kid)
          && s.payload !== null && Buffer.from(s.payload).toString("utf8") === PAYLOAD && hex(s.signature) === e.signature,
          "tag 18, protected {1: alg, 4: kid}, an empty unprotected map, the payload and the signature");
    const tbs = cose.sigStructure(s.protectedBytes, new Uint8Array(0), s.payload);
    check(`${n} Sig_structure`, hex(tbs) === e.toBeSigned, `built ${hex(tbs).slice(0, 24)}..., expected ${e.toBeSigned.slice(0, 24)}...`);
    const v = cose.verifySign1(msg, unhex(e.pub), { expectAlg: e.alg });
    check(`${n} verifies`, v.ok, v.ok ? "" : v.reason);
    const remade = cose.signSign1({ name: n, seed: unhex(e.seed), payload: new TextEncoder().encode(PAYLOAD),
                                    protectedExtra: new Map([[4, kid]]), deterministic: true });
    check(`${n} deterministic COSE_Sign1 byte for byte`, hex(remade) === e.sign1, `remade ${remade.length} bytes, the appendix ${e.sign1.length / 2}`);
    check(`${n} the writer reproduces the appendix's encoding`, hex(cbor.encode(cbor.decode(msg))) === e.sign1, "decode then encode changed the bytes");
  });
  section(`${n} refusals`, () => {
    const msg = unhex(e.sign1);
    const pub = unhex(e.pub);
    const flip = (bytes, at) => { const c = bytes.slice(); c[at] ^= 0x01; return c; };
    const sigAt = msg.length - 10;
    const payloadAt = msg.indexOf(0x68, 45); // the payload's first byte, after the protected header
    const v1 = cose.verifySign1(flip(msg, sigAt), pub);
    check(`${n} refuses a flipped signature bit`, !v1.ok && /does not verify/.test(v1.reason), v1.ok ? "verified" : v1.reason);
    const v2 = cose.verifySign1(flip(msg, payloadAt), pub);
    check(`${n} refuses a flipped payload bit`, !v2.ok, "verified");
    const v3 = cose.verifySign1(flip(msg, 12), pub);
    check(`${n} refuses a flipped protected-header bit`, !v3.ok, "verified");
    const other = examples.find((x) => x.name !== n);
    const v4 = cose.verifySign1(msg, unhex(other.pub), { expectAlg: other.alg });
    check(`${n} refuses a key of another parameter set`, !v4.ok && /alg/.test(v4.reason), v4.ok ? "verified" : v4.reason);
    const short = cbor.encode(new cbor.CborTag(18, [cose.decodeSign1(msg).protectedBytes, new Map(), cose.decodeSign1(msg).payload, unhex(e.signature).slice(1)]));
    const v5 = cose.verifySign1(short, pub);
    check(`${n} refuses a signature one byte short`, !v5.ok && /bytes, not/.test(v5.reason), v5.ok ? "verified" : v5.reason);
    const v6 = cose.verifySign1(msg, pub, { externalAad: Uint8Array.of(1) });
    check(`${n} refuses a different external_aad`, !v6.ok, "verified");
  });
}

// -------------------------------------------------------------------------------------------------
// 3. CBOR: RFC 8949 Appendix A's integer examples, map-key order, and the input a reader must refuse.
// -------------------------------------------------------------------------------------------------
section("cbor", () => {
  const ints = [[0, "00"], [23, "17"], [24, "1818"], [25, "1819"], [100, "1864"], [255, "18ff"], [256, "190100"], [1000, "1903e8"],
                [65535, "19ffff"], [65536, "1a00010000"], [1000000, "1a000f4240"], [4294967295, "1affffffff"],
                [4294967296, "1b0000000100000000"], [1000000000000, "1b000000e8d4a51000"], [-1, "20"], [-10, "29"],
                [-24, "37"], [-25, "3818"], [-100, "3863"], [-1000, "3903e7"]];
  for (const [v, h] of ints) check(`cbor integer ${v}`, hex(cbor.encode(v)) === h && cbor.decode(unhex(h), { deterministic: true }) === v, `wrote ${hex(cbor.encode(v))}, expected ${h}`);
  check("cbor text and bytes", hex(cbor.encode("IETF")) === "6449455446" && hex(cbor.encode(Uint8Array.of(1, 2, 3, 4))) === "4401020304"
        && hex(cbor.encode([1, [2, 3], [4, 5]])) === "8301820203820405", "RFC 8949 Appendix A's examples");
  const m = cbor.encode(new Map([["b", 1], [10, 2], ["a", 3], [-1, 4], [100, 5]]));
  check("cbor map keys in deterministic order", hex(m) === "a50a021864052004616103616201", `wrote ${hex(m)}`);
  const refuse = (label, h, opts, pattern) => {
    let msg = "";
    try { cbor.decode(unhex(h), opts); } catch (err) { msg = err.message; }
    check(`cbor refuses ${label}`, pattern.test(msg), msg ? `refused for another reason: ${msg}` : "accepted");
  };
  refuse("an indefinite-length array", "9f01ff", {}, /indefinite/);
  refuse("a non-shortest argument when deterministic", "1817", { deterministic: true }, /extra byte/);
  check("cbor reads a non-shortest argument when not deterministic", cbor.decode(unhex("1817")) === 23, "refused");
  refuse("a duplicate map key", "a201010102", {}, /duplicate/);
  refuse("map keys out of order when deterministic", "a202010101", { deterministic: true }, /out of deterministic order/);
  refuse("bytes after the item", "0000", {}, /left after/);
  refuse("an array of 2^32 items in nine bytes", "9b0000000100000000", {}, /ends inside/);
  refuse("a byte string longer than the input", "5a00010000", {}, /ends inside/);
  refuse("nesting deeper than 32", "81".repeat(40) + "00", {}, /deeper/);
  refuse("text that is not UTF-8", "62c328", {}, /UTF-8/);
  refuse("a byte-string map key", "a1410000", {}, /neither an integer nor text/);
  refuse("a two-byte simple value below 32", "f810", {}, /not well-formed/);
  refuse("a reserved additional information", "1c", {}, /reserved/);
  refuse("a float when deterministic", "f93c00", { deterministic: true }, /float/);
  check("cbor reads a half float", cbor.decode(unhex("f93c00")) === 1 && cbor.decode(unhex("f9c400")) === -4, "half floats misread");
});

// -------------------------------------------------------------------------------------------------
// 4. The Python side's modes.
// -------------------------------------------------------------------------------------------------
const emit = arg("emit");
if (emit) {
  section("emit", () => {
    const outCases = [];
    for (const name of ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]) {
      const seed = crypto.getRandomValues(new Uint8Array(32));
      const payload = new TextEncoder().encode(`fresh ${name} message from the browser module`);
      const sign1 = cose.signSign1({ name, seed, payload });
      outCases.push({ name, alg: cose.ML_DSA[name].alg, pub: hex(cose.publicFromSeed(name, seed)), sign1: hex(sign1) });
      seed.fill(0);
    }
    writeFileSync(emit, JSON.stringify(outCases, null, 1));
    check("emit", outCases.length === 3, "three cases");
  });
}
const foreign = arg("foreign");
if (foreign) {
  section("foreign", () => {
    const cases = JSON.parse(readFileSync(foreign, "utf8"));
    check("foreign cases present", Array.isArray(cases) && cases.length > 0, "no cases");
    for (const c of cases) {
      const v = cose.verifySign1(unhex(c.sign1), unhex(c.pub), { expectAlg: c.alg });
      check(`foreign ${c.label}`, v.ok === c.expect, v.ok ? "verified, but must not" : `not verified (${v.reason}), but must`);
    }
  });
}

rmSync(dir, { recursive: true, force: true });
if (failures.length) {
  console.error(`check:c2pa FAILED (${failures.length} of ${failures.length + passes.length}):\n  ` + failures.join("\n  "));
  process.exit(1);
}
console.log(`check:c2pa OK: ${passes.length} checks (RFC 9964 Appendix A.2's three examples byte for byte, the refusals, RFC 8949's integers and the strict reader)`);
