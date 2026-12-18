// Round 86, batch 46 (PQ24): the browser's own ML-DSA and ML-KEM as a second implementation.
//
// Everything this project signs with ML-DSA-65 -- the AI provenance records, the MCP envelopes -- goes through one
// library, @noble/post-quantum. A bug there would be invisible to every test that also uses it, including the ACVP
// vectors on /validations, because the vectors check the library against the standard and not against anyone else.
// Chrome 155 and later ship ML-DSA and ML-KEM in WebCrypto (the WICG Modern Algorithms work), written by other people
// in another language. This walks the same seeds through both and requires them to agree.
//
// What can and cannot be compared, established by probing Chrome 157 on 2026-12-17:
//   - A seed import yields a private key only. There is no route from a seed to the public key: exportKey("raw-public")
//     and exportKey("spki") both raise InvalidAccessError on it, and importKey rejects the usages ["sign","verify"].
//     So key generation is checked by its effect instead: WebCrypto signs with a key imported from a seed, and the
//     public key @noble derived from that same seed verifies the signature. If the two expanded the seed differently
//     the verification would fail.
//   - Signing is hedged, so two signatures over one message differ and signatures cannot be compared byte for byte.
//     Cross-verification is the check, in both directions, which is the stronger statement anyway. @noble hedges too
//     (measured 2026-12-17), as FIPS 204 has it by default, so the randomness is not a difference between the two and
//     is not evidence of anything about their independence.
//   - ML-KEM encapsulation is randomised too, so the check is cross-decapsulation in both directions.
//   - A flipped ciphertext byte does not raise: ML-KEM rejects implicitly (FIPS 203, 7.3) and returns a different
//     shared secret. The check requires a different secret, not an error.
//   - Chrome 157 has ML-DSA-44, -65, -87 and ML-KEM-768, -1024, and does NOT recognise ML-KEM-512. Recorded, not
//     claimed as coverage.
//
// This says nothing about either implementation being validated or certified. It says they agree here.
//
// Usage: node scripts/check_webcrypto_second_implementation.mjs
//   CHROME=...                  the browser to drive (default google-chrome)
//   WEBCRYPTO_PQC_OPTIONAL=1    a browser without the algorithms reports and exits 0 instead of failing. For CI, whose
//                               runner image pins its own Chrome. It never relaxes a disagreement: if the algorithms
//                               are there, every check below must pass.

import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ml_dsa44, ml_dsa65, ml_dsa87 } from "@noble/post-quantum/ml-dsa.js";
import { ml_kem768, ml_kem1024 } from "@noble/post-quantum/ml-kem.js";
import { refuseABusyDebuggingPort, stopTheBrowserWithTheScript } from "./debugging_port.mjs";

const CHROME = process.env.CHROME ?? "google-chrome";
const CDP_PORT = Number(process.env.WEBCRYPTO_CDP_PORT ?? process.env.CDP_PORT ?? 9418);
const PAGE_PORT = Number(process.env.WEBCRYPTO_PAGE_PORT ?? 4188);
const OPTIONAL = process.env.WEBCRYPTO_PQC_OPTIONAL === "1";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const hex = (u) => [...new Uint8Array(u)].map((b) => b.toString(16).padStart(2, "0")).join("");
const unhex = (h) => Uint8Array.from(h.match(/../g).map((x) => parseInt(x, 16)));
const seedOf = (n, salt) => Uint8Array.from({ length: n }, (_, i) => (i * 7 + salt * 31 + 3) & 0xff);

let failures = 0;
const checks = [];
const ok = (name, pass, detail = "") => {
  checks.push({ name, pass, detail });
  if (!pass) { failures++; console.error(`FAIL  ${name}${detail ? ` -- ${detail}` : ""}`); }
};

// Before anything is served or started: a browser already on the debugging port would be driven instead of ours.
await refuseABusyDebuggingPort(CDP_PORT, "check_webcrypto_second_implementation.mjs");

// WebCrypto's post-quantum algorithms need a secure context, and about:blank is not one: crypto.subtle is undefined
// there, which looks exactly like a browser without the algorithms. Serve a page on 127.0.0.1, which is secure.
const server = createServer((_, res) => {
  res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
  res.end("<!doctype html><title>second implementation</title><p>checking");
});
// A busy port must say so: with only a resolve callback, listen's "error" event has no handler, the promise never
// settles and the gate hangs instead of failing.
try {
  await new Promise((res, rej) => {
    server.once("error", rej);
    server.listen(PAGE_PORT, "127.0.0.1", () => { server.removeListener("error", rej); res(undefined); });
  });
} catch (e) {
  console.error(`FAIL  cannot serve the page on 127.0.0.1:${PAGE_PORT}: ${e?.message ?? e}.`
    + " Set WEBCRYPTO_PAGE_PORT to a free port.");
  process.exit(1);
}
const ORIGIN = `http://127.0.0.1:${PAGE_PORT}/`;

const profile = mkdtempSync(join(tmpdir(), "qsh-webcrypto-"));
const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${CDP_PORT}`, `--user-data-dir=${profile}`,
  "--no-first-run", ...(process.env.CI ? ["--no-sandbox"] : []), ORIGIN], { stdio: "ignore" });
stopTheBrowserWithTheScript(chrome, () => { server.close(); rmSync(profile, { recursive: true, force: true }); });

let ws, nextId = 0;
const pending = new Map();
const connect = async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const v = await (await fetch(`http://127.0.0.1:${CDP_PORT}/json/version`)).json();
      ws = new WebSocket(v.webSocketDebuggerUrl);
      await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
      ws.onmessage = (e) => {
        const m = JSON.parse(e.data);
        const p = pending.get(m.id);
        if (p) { pending.delete(m.id); m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); }
      };
      return v.Browser ?? "unknown";
    } catch { await sleep(200); }
  }
  throw new Error("Chrome's DevTools endpoint never came up");
};

const cleanUp = () => {
  try { ws?.close(); } catch { /* already gone */ }
  chrome.kill();
  server.close();
  try { rmSync(profile, { recursive: true, force: true }); } catch { /* a temp dir */ }
};

try {
  const browser = await connect();
  const send = (method, params = {}, sessionId) => new Promise((res, rej) => {
    const id = ++nextId; pending.set(id, { res, rej });
    ws.send(JSON.stringify({ id, method, params, sessionId }));
  });
  const { targetId } = await send("Target.createTarget", { url: ORIGIN });
  const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
  const run = async (expr) => {
    const r = await send("Runtime.evaluate",
      { expression: expr, awaitPromise: true, returnByValue: true }, sessionId);
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 400));
    return r.result.value;
  };
  // The target is created with the URL but may still be on about:blank when the first evaluate lands, and about:blank
  // has no crypto.subtle -- which reads exactly like a browser without the algorithms. Wait for the page itself.
  let env = { secure: false, subtle: false, port: "" };
  for (let i = 0; i < 60; i++) {
    env = await run(`({secure: isSecureContext, subtle: !!(globalThis.crypto && crypto.subtle), port: location.port})`);
    if (env.secure && env.subtle && env.port === String(PAGE_PORT)) break;
    await sleep(100);
  }
  if (!env.secure || !env.subtle) throw new Error(`${ORIGIN} never became a secure context with crypto.subtle -- this script's own bug (port seen: ${env.port || "none"})`);

  await run(`window.h2b=(h)=>Uint8Array.from(h.match(/../g).map(x=>parseInt(x,16)));`
    + `window.b2h=(u)=>[...new Uint8Array(u)].map(b=>b.toString(16).padStart(2,'0')).join('');1`);

  const present = await run(`(async()=>{const o={};for(const n of `
    + `["ML-DSA-44","ML-DSA-65","ML-DSA-87","ML-KEM-512","ML-KEM-768","ML-KEM-1024"]){`
    + `try{await crypto.subtle.generateKey({name:n},true,n.startsWith("ML-DSA")?["sign","verify"]:["encapsulateBits","decapsulateBits"]);o[n]=true;}`
    + `catch{o[n]=false;}}return o;})()`);

  const needed = ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87", "ML-KEM-768", "ML-KEM-1024"];
  const missing = needed.filter((n) => !present[n]);
  if (missing.length) {
    const msg = `${browser} does not offer ${missing.join(", ")} in WebCrypto`;
    if (OPTIONAL) {
      console.log(`check_webcrypto_second_implementation: SKIPPED - ${msg}`);
      console.log("  (WEBCRYPTO_PQC_OPTIONAL=1; a disagreement would still fail, an absent algorithm does not)");
      cleanUp();
      process.exit(0);
    }
    throw new Error(`${msg}. Chrome 155 and later have them; run with WEBCRYPTO_PQC_OPTIONAL=1 to let this pass.`);
  }
  // Recorded, not required: Chrome 157 ships 768 and 1024 and not 512, so nothing here covers ML-KEM-512.
  console.log(`  ${browser}: ML-KEM-512 ${present["ML-KEM-512"] ? "present" : "absent (expected; not covered here)"}`);

  const DSA = { "ML-DSA-44": ml_dsa44, "ML-DSA-65": ml_dsa65, "ML-DSA-87": ml_dsa87 };
  for (const [name, lib] of Object.entries(DSA)) {
    for (let s = 0; s < 4; s++) {
      const xi = seedOf(32, s);
      const keys = lib.keygen(xi);
      const msg = new TextEncoder().encode(`${name} seed ${s}: the same bytes through two implementations`);
      const nobleSig = lib.sign(msg, keys.secretKey);

      const r = await run(`(async()=>{
        const xi=h2b("${hex(xi)}"), msg=h2b("${hex(msg)}");
        const sk=await crypto.subtle.importKey("raw-seed", xi, {name:"${name}"}, true, ["sign"]);
        const pkcs8=b2h(await crypto.subtle.exportKey("pkcs8", sk));
        const mine=b2h(await crypto.subtle.sign({name:"${name}"}, sk, msg));
        const theirs=await crypto.subtle.importKey("raw-public", h2b("${hex(keys.publicKey)}"),
          {name:"${name}"}, true, ["verify"]);
        const acceptsNoble=await crypto.subtle.verify({name:"${name}"}, theirs, h2b("${hex(nobleSig)}"), msg);
        const flipped=h2b("${hex(nobleSig)}"); flipped[0]^=1;
        const acceptsFlipped=await crypto.subtle.verify({name:"${name}"}, theirs, flipped, msg);
        const otherMsg=h2b("${hex(msg)}"); otherMsg[0]^=1;
        const acceptsOtherMsg=await crypto.subtle.verify({name:"${name}"}, theirs, h2b("${hex(nobleSig)}"), otherMsg);
        return {pkcs8, mine, acceptsNoble, acceptsFlipped, acceptsOtherMsg};
      })()`);

      // The same seed expanded the same way on both sides: the browser signed with a key it built from the seed, and
      // the public key @noble built from that seed accepts the signature.
      ok(`${name} seed ${s}: @noble's seed-derived public key verifies the browser's signature`,
        lib.verify(unhex(r.mine), msg, keys.publicKey));
      ok(`${name} seed ${s}: the browser verifies @noble's signature`, r.acceptsNoble === true);
      ok(`${name} seed ${s}: the browser rejects that signature with one byte flipped`, r.acceptsFlipped === false);
      ok(`${name} seed ${s}: the browser rejects it against a changed message`, r.acceptsOtherMsg === false);
      // A seed-imported private key is the seed in a DER wrapper, nothing more.
      ok(`${name} seed ${s}: the browser's PKCS#8 for a seeded key ends in that seed`,
        r.pkcs8.endsWith(hex(xi)) && r.pkcs8.length / 2 === 32 + 22,
        `${r.pkcs8.length / 2} bytes`);

      // A negative control, so a passing run means something: give the browser a different seed and the agreement
      // above must break.
      if (s === 0) {
        const other = seedOf(32, 99);
        const n = await run(`(async()=>{
          const sk=await crypto.subtle.importKey("raw-seed", h2b("${hex(other)}"), {name:"${name}"}, true, ["sign"]);
          return b2h(await crypto.subtle.sign({name:"${name}"}, sk, h2b("${hex(msg)}")));
        })()`);
        ok(`${name}: a signature from a different seed does NOT verify under this public key`,
          lib.verify(unhex(n), msg, keys.publicKey) === false);
      }
    }
  }

  const KEM = { "ML-KEM-768": ml_kem768, "ML-KEM-1024": ml_kem1024 };
  for (const [name, lib] of Object.entries(KEM)) {
    for (let s = 0; s < 4; s++) {
      const dz = seedOf(64, s);                       // d || z, FIPS 203's key generation seed
      const keys = lib.keygen(dz);
      const mine = lib.encapsulate(keys.publicKey);

      const r = await run(`(async()=>{
        const sk=await crypto.subtle.importKey("raw-seed", h2b("${hex(dz)}"), {name:"${name}"}, true, ["decapsulateBits"]);
        const fromTheirs=b2h(await crypto.subtle.decapsulateBits({name:"${name}"}, sk, h2b("${hex(mine.cipherText)}")));
        const ek=await crypto.subtle.importKey("raw-public", h2b("${hex(keys.publicKey)}"),
          {name:"${name}"}, true, ["encapsulateBits"]);
        const e=await crypto.subtle.encapsulateBits({name:"${name}"}, ek);
        const bad=h2b("${hex(mine.cipherText)}"); bad[0]^=1;
        const fromBad=b2h(await crypto.subtle.decapsulateBits({name:"${name}"}, sk, bad));
        return {fromTheirs, ct:b2h(e.ciphertext), ss:b2h(e.sharedKey), fromBad};
      })()`);

      // Both directions, from the same d || z: either side's ciphertext opens to the same secret on the other.
      ok(`${name} seed ${s}: the browser decapsulates @noble's ciphertext to @noble's secret`,
        r.fromTheirs === hex(mine.sharedSecret));
      ok(`${name} seed ${s}: @noble decapsulates the browser's ciphertext to the same secret`,
        hex(lib.decapsulate(unhex(r.ct), keys.secretKey)) === r.ss);
      // FIPS 203, 7.3: a bad ciphertext is rejected implicitly. It does not raise; it returns another secret.
      ok(`${name} seed ${s}: one flipped ciphertext byte gives a different secret, not an error`,
        r.fromBad !== hex(mine.sharedSecret) && r.fromBad.length === hex(mine.sharedSecret).length);

      if (s === 0) {
        const other = seedOf(64, 99);
        const n = await run(`(async()=>{
          const sk=await crypto.subtle.importKey("raw-seed", h2b("${hex(other)}"), {name:"${name}"}, true, ["decapsulateBits"]);
          return b2h(await crypto.subtle.decapsulateBits({name:"${name}"}, sk, h2b("${hex(mine.cipherText)}")));
        })()`);
        ok(`${name}: a different seed does NOT open this ciphertext to the same secret`, n !== hex(mine.sharedSecret));
      }
    }
  }
} catch (e) {
  console.error(`FAIL  ${e.message}`);
  failures++;
} finally {
  cleanUp();
}

const total = checks.length;
if (failures) {
  console.error(`\ncheck_webcrypto_second_implementation: ${failures} of ${total} failed`);
  process.exit(1);
}
console.log(`check_webcrypto_second_implementation: OK - ${total} checks: the same seeds through`
  + " @noble/post-quantum and the browser's own ML-DSA-44/65/87 and ML-KEM-768/1024 agree,"
  + " each way, and disagree when a seed, a byte or a message is changed");
// The MessageChannel the scheduler opens keeps the loop alive (batch 45).
process.exit(0);
