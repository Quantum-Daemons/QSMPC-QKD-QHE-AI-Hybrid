#!/usr/bin/env node
/**
 * A real slot vector's CKKS encoding is real on node-seal's own build, read without its decoder (Round 86, batch 36;
 * review PI-14).
 *
 * `decryptOutputs` in `src/lib/clientFHE.ts` floods only the REAL parts of the slots its 0/1 mask zeroes
 * (`CKKS_FLOOD_BITS`). That is enough only if a real vector's encoding error is itself real, so that the masked slots'
 * imaginary parts carry noise and nothing of the partial sums. It was shown on TenSEAL's SEAL, whose encoder node-seal
 * shares (`tests/test_r84_medtel_ckks_decrypts_only_outputs.py`), and not on node-seal's build, whose `decodeFloat64`
 * returns real parts only. A real slot vector encodes to a polynomial whose coefficients satisfy m_k = -m_(N-k), so
 * this checks that on node-seal itself, on the integers:
 *
 *   1. each plaintext's coefficients are read through SEAL's integer inverse NTT (a transparent ciphertext in the
 *      `allows` build, whose only use here is that one transform; the page uses `throws`) and recombined by CRT over
 *      the level's primes; the transform round-trips bit for bit;
 *   2. the page's four mask layouts and a weights and an input vector at the page's scale encode to EXACTLY
 *      antisymmetric coefficients, so their encoding error is exactly real;
 *   3. a product shaped like the page's (x times w at 2^80, a rotate-and-add, the 0/1 mask to 2^120), decrypted here
 *      with no flood, evaluated at each slot by this file's own canonical embedding (slot i at zeta^(3^i), SEAL's
 *      generator 3), which first has to agree with SEAL's decoder on the real parts: the masked slots' imaginary parts
 *      sit below 1e-14 (the TenSEAL test's bar), and their real residual, the part the flood covers, above it.
 *
 * Run: npm run check:ckks-real-encoding
 */
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const DIST = join(WEB, "node_modules/node-seal/dist");
const fhe = JSON.parse(readFileSync(join(WEB, "src/lib/config.defaults.json"), "utf8")).fhe;
const N = fhe.poly_modulus_degree, BITS = fhe.coeff_mod_bit_sizes, SCALE = 2 ** fhe.global_scale_bits, SLOTS = N / 2;
//: The layouts `tests/test_r84_medtel_ckks_decrypts_only_outputs.py` reads on TenSEAL: (stride, outputs).
const LAYOUTS = [[16, 196], [256, 16], [8, 512], [32, 1]];

let failed = 0;
const check = (ok, what) => { console.log(`${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) failed++; };

const T = await (await import(pathToFileURL(join(DIST, "index_throws.js")).href)).default();
const A = await (await import(pathToFileURL(join(DIST, "index_allows.js")).href)).default();
const contextOf = (seal) => {
  const p = new seal.EncryptionParameters(seal.SchemeType.ckks);
  p.setPolyModulusDegree(N);
  p.setCoeffModulus(seal.CoeffModulus.Create(N, Int32Array.from(BITS)));
  return new seal.SEALContext(p, true, seal.SecLevelType.tc128);
};
const ctx = contextOf(T), ctxA = contextOf(A);
const kg = new T.KeyGenerator(ctx);
const encoder = new T.CKKSEncoder(ctx), encryptor = new T.Encryptor(ctx, kg.createPublicKey());
const decryptor = new T.Decryptor(ctx, kg.secretKey()), evaluator = new T.Evaluator(ctx);
const galois = kg.createGaloisKeysWithSteps(Int32Array.from([1]));
const evA = new A.Evaluator(ctxA), encA = new A.Encryptor(ctxA, new A.KeyGenerator(ctxA).createPublicKey());
const zeroA = new A.Plaintext();
new A.CKKSEncoder(ctxA).encode(Float64Array.from([0]), SCALE, zeroA);

// The first data level's primes, from the context itself (its parameters already leave out the special prime).
const coeffModulus = ctx.firstContextData().parms().coeffModulus();
const PRIMES = Array.from({ length: coeffModulus.size() }, (_, j) => coeffModulus.get(j).value());
if (PRIMES.length !== BITS.length - 1) throw new Error(`${PRIMES.length} data-level primes for a chain of ${BITS.length}`);

const u64 = (b, off, n) => {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  return Array.from({ length: n }, (_, i) => dv.getBigUint64(off + 8 * i, true));
};

/** A plaintext's centred integer coefficients, by SEAL's inverse NTT and CRT: no floating point anywhere. */
function coefficients(pt) {
  const raw = pt.saveToArray(T.ComprModeType.none);
  const n = pt.coeffCount(), primes = n / N;
  if (!pt.isNttForm() || !Number.isInteger(primes)) throw new Error(`expected an NTT-form plaintext, coeffCount ${n}`);
  // The serialised data array ends the object: its length, then its n words.
  if (u64(raw, raw.byteLength - 8 * n - 8, 1)[0] !== BigInt(n)) throw new Error("unexpected plaintext layout");
  const residues = u64(raw, raw.byteLength - 8 * n, n);
  // c0 = the polynomial, c1 = 0, at the plaintext's level: an encryption of zero lends its layout.
  const ct = new A.Ciphertext();
  encA.encrypt(zeroA, ct);
  if (ct.coeffModulusSize() !== primes) throw new Error(`level: ${ct.coeffModulusSize()} primes, the plaintext ${primes}`);
  const cb = ct.saveToArray(A.ComprModeType.none), cn = 2 * n, off = cb.byteLength - 8 * cn;
  if (u64(cb, off - 8, 1)[0] !== BigInt(cn)) throw new Error("unexpected ciphertext layout");
  const dv = new DataView(cb.buffer, cb.byteOffset, cb.byteLength);
  for (let i = 0; i < cn; i++) dv.setBigUint64(off + 8 * i, i < n ? residues[i] : 0n, true);
  const poly = new A.Ciphertext();
  poly.loadFromArray(ctxA, cb);
  evA.cipherTransformFromNttInplace(poly);
  const ob = poly.saveToArray(A.ComprModeType.none);
  const coeffRes = u64(ob, ob.byteLength - 8 * cn, n);
  evA.cipherTransformToNttInplace(poly);
  const bb = poly.saveToArray(A.ComprModeType.none);
  const back = u64(bb, bb.byteLength - 8 * cn, n);
  roundTrips &&= back.every((v, i) => v === residues[i]);
  for (const o of [ct, poly]) o.delete();
  const q = PRIMES.slice(0, primes), Q = q.reduce((a, b) => a * b, 1n);
  const basis = q.map((qi) => {
    const Mi = Q / qi;
    let inv = 1n, b = Mi % qi;
    for (let e = qi - 2n; e > 0n; e >>= 1n) { if (e & 1n) inv = (inv * b) % qi; b = (b * b) % qi; }
    return Mi * inv;
  });
  return Array.from({ length: N }, (_, k) => {
    let x = 0n;
    for (let j = 0; j < primes; j++) x += coeffRes[j * N + k] * basis[j];
    x %= Q;
    return x > Q / 2n ? x - Q : x;
  });
}
let roundTrips = true;

/** Pairs (k, N - k) whose coefficients do not cancel; 0 means the polynomial's slot values are exactly real. */
const asymmetricPairs = (m) => { let n = 0; for (let k = 1; k < N; k++) if (m[k] + m[N - k] !== 0n) n++; return n; };

/** This file's own canonical embedding: slot i = sum_k m_k zeta^(g_i k) / scale, zeta = exp(i pi / N), g_i = 3^i mod 2N. */
const COS = new Float64Array(2 * N), SIN = new Float64Array(2 * N);
for (let t = 0; t < 2 * N; t++) { COS[t] = Math.cos((Math.PI * t) / N); SIN[t] = Math.sin((Math.PI * t) / N); }
const GEN = new Array(SLOTS); GEN[0] = 1;
for (let i = 1; i < SLOTS; i++) GEN[i] = (GEN[i - 1] * 3) % (2 * N);
function slotValues(m, scale, which) {
  const c = m.map((x) => Number(x) / scale);
  return which.map((i) => {
    let re = 0, im = 0;
    for (let k = 0, e = 0; k < N; k++, e = (e + GEN[i]) % (2 * N)) { re += c[k] * COS[e]; im += c[k] * SIN[e]; }
    return { re, im };
  });
}

let seed = 20261206;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648) * 2 - 1;
const encode = (v, scale) => { const p = new T.Plaintext(); encoder.encode(v, scale, p); return p; };

for (const [label, v] of [["a weights vector", Float64Array.from({ length: SLOTS }, rnd)],
                          ["an input vector", Float64Array.from({ length: SLOTS }, () => 4 * rnd())]]) {
  const n = asymmetricPairs(coefficients(encode(v, SCALE)));
  check(n === 0, `${label} at 2^${Math.log2(SCALE)} encodes to antisymmetric coefficients (${n} of ${N - 1} pairs differ)`);
}

for (const [stride, count] of LAYOUTS) {
  const tag = `${stride}x${count}`;
  const mask = new Float64Array(SLOTS);
  for (let i = 0; i < count; i++) mask[i * stride] = 1;
  const pm = encode(mask, SCALE);
  const n = asymmetricPairs(coefficients(pm));
  check(n === 0, `mask ${tag}: antisymmetric coefficients (${n} of ${N - 1} pairs differ), so its encoding error is real`);

  const x = Float64Array.from({ length: SLOTS }, rnd), w = Float64Array.from({ length: SLOTS }, rnd);
  const cx = new T.Ciphertext(), prod = new T.Ciphertext(), rot = new T.Ciphertext(), acc = new T.Ciphertext();
  const masked = new T.Ciphertext(), d = new T.Plaintext();
  encryptor.encrypt(encode(x, SCALE), cx);
  evaluator.multiplyPlain(cx, encode(w, SCALE), prod);
  evaluator.rotateVector(prod, 1, galois, rot);
  evaluator.add(prod, rot, acc);
  evaluator.multiplyPlain(acc, pm, masked);
  decryptor.decrypt(masked, d);   // no flood: this check reads what the flood is added to
  const scale = masked.scale(), m = coefficients(d);
  const outs = Array.from({ length: count }, (_, i) => i * stride);
  const others = [];
  for (let i = 1; i < SLOTS && others.length < 256; i += 13) if (i % stride !== 0 || i / stride >= count) others.push(i);
  const o = slotValues(m, scale, outs), q = slotValues(m, scale, others);
  const seal = encoder.decodeFloat64(d);
  const agree = Math.max(...outs.map((i, k) => Math.abs(o[k].re - seal[i])), ...others.map((i, k) => Math.abs(q[k].re - seal[i])));
  check(agree < 1e-12, `${tag}: this file's embedding gives SEAL's decoded real parts (largest difference ${agree.toExponential(2)})`);
  const want = (i) => x[i] * w[i] + x[(i + 1) % SLOTS] * w[(i + 1) % SLOTS];
  const outErr = Math.max(...outs.map((i, k) => Math.abs(o[k].re - want(i))));
  check(outErr < 1e-6, `${tag}: the output slots hold the rotate-and-add (largest error ${outErr.toExponential(2)})`);
  const imag = Math.max(...q.map((s) => Math.abs(s.im)));
  const real = q.map((s) => Math.abs(s.re)).sort((a, b) => a - b)[q.length >> 1];
  // The TenSEAL test's bar, and its order: imaginary parts below 1e-14, which the real residual (the flood's part) exceeds.
  check(imag < 1e-14 && 1e-14 < real,
    `${tag}: masked slots' imaginary parts at most ${imag.toExponential(2)}, under 1e-14, which their real residual exceeds (median ${real.toExponential(2)})`);
  for (const ob of [cx, prod, rot, acc, masked, d, pm]) ob.delete();
}
check(roundTrips, "SEAL's inverse and forward NTT round-trip every plaintext read here, bit for bit");

if (failed) { console.log(`check_ckks_real_encoding: ${failed} FAILED`); process.exit(1); }
console.log("check_ckks_real_encoding: OK");
