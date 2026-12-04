/**
 * The finance square student evaluated end to end under CKKS, one row a slot (Round 86, batch 4;
 * references/finance-square-student-preregistration.md).
 *
 * The network is dense 114 -> 128 with batch norm folded in, the square, dense 128 -> 2, the validation threshold folded
 * into the last bias (scripts/train/finance_square_student.py). The client scales and clips each row, then encrypts each
 * of the 114 inputs as its own ciphertext over a block of rows (N / 2 rows a block) and holds the secret key; the
 * evaluator computes every hidden unit as a plaintext-weight combination of the input ciphertexts, squares it, and folds
 * it into the logits, which come back as one ciphertext a class (two for finance) only the client can decrypt. Three levels: a
 * plaintext-weight product, a ciphertext square, a plaintext-weight product, so the medical square students' sets
 * (A2: N = 8192, 202 bits; B: N = 16384, 240 bits) hold it. No rotation, so no Galois keys.
 *
 * COST. node-seal encodes a constant only as a full vector (about 0.6 ms at N = 8192), and the first layer needs
 * 14,592 of them. Each weight is therefore encoded once for a group of blocks and applied to every block in the group;
 * the group is sized so that its input ciphertexts stay near 0.6 GB of the wasm heap.
 *
 * WHAT THIS IS NOT. The weights are public and the evaluator knows the network; it is the threat model of the medical
 * page's CKKS students. Both parties run in one process here.
 *
 * ON THE FINANCE PAGE SINCE F7b. F7 (references/finance-square-student-preregistration.md) did not adopt this network
 * against the same network with a ReLU; F7b (references/finance-square-student-page-preregistration.md) adopted it
 * against the linear student under parameter set A2, and on the owner's choice of 2026-11-25 it replaces the linear
 * student on the finance page, through `runSquareTabularOffThread` below. The trainers run this module on every test row
 * for the records (`scripts/train/finance_square_student.py ckks`, `scripts/train/finance_square_student_page.py ckks`),
 * and tests/test_r86_finance_square_ckks_in_node.py holds it to a NumPy reference.
 *
 * K OUTPUTS (Round 86, batch 12). The output layer may have any number of classes from two, one logit and one ciphertext
 * a class in `classes`' order, the decision the first class with the largest logit (`argmaxAt`), which for two outputs is
 * the finance rule unchanged: class 1 only when its logit is larger. The same test holds a nine-class network of the
 * telecom shape (30 inputs, 64 units) to its NumPy reference.
 *
 * HOW LARGE A LOGIT MAY BE (Round 86, batch 27). After the third rescale only the first data prime is left, so a slot
 * value decrypts without wrapping only while it stays below that prime over twice the final scale (`squareHeadroom`:
 * 8,191.58 under A2, 524,282.95 under B); before that rescale the bound is the same. Every coefficient of an encoded
 * vector is at most its largest slot value, so rows that each stay below it never wrap, whatever the batch.
 * scripts/certify_square_logit_bound.py proves that bound for every row of finance's clip box; telecom's network
 * reaches past it at the corners of its box and the encoder's head has no box. So the module computes every row's
 * plaintext logits before it encrypts, counts the rows at or past HEADROOM_SHARE of the headroom (before and after the
 * offset is added), returns the count, and with `refuseOverHeadroom`, which the page's path always sets, stops before
 * encrypting anything. The check is per row, so it is sufficient, not necessary: a batch whose rows average out may
 * decrypt correctly with a row past it, and the module refuses it rather than decide which.
 */
import sealWasmUrl from "/node_modules/node-seal/dist/seal_throws.wasm?url";
import { argmaxAt, plainLogits, scaleRow, type SquareTabParams, type SquareTabWeights } from "./squareTabularMath";
export { argmaxAt, plainLogits, scaleRow } from "./squareTabularMath";
export type { SquareTabParams, SquareTabWeights } from "./squareTabularMath";

export interface SquareTabRun {
  set: string; rows: number; blocks: number;
  /** Decrypted logits, row-major, one a class in `classes`' order (finance: [2 r] licit, [2 r + 1] laundering). */
  logits: Float64Array;
  /** The same in the clear, float64. */
  plain: Float64Array;
  maxAbsError: number; decisionsDiffer: number;
  keyMs: number; keyBytes: number;
  /** What the set's chain leaves after the third rescale over twice the final scale (`squareHeadroom`), and how many
   *  rows' plaintext logits, before or after the offset, reach HEADROOM_SHARE of it. */
  headroom: number; rowsOverHeadroom: number;
  /** Per full block: the median times, and what crossed. */
  per_block: { rows: number; encrypt_ms: number; evaluate_ms: number; decrypt_ms: number;
               ciphertexts: { input: number; output: number }; bytes: { input: number; output: number } };
}

export interface SquareTabOptions {
  /** Stop before encrypting when a row's plaintext logits reach HEADROOM_SHARE of the headroom (the page sets it). */
  refuseOverHeadroom?: boolean;
}

/** The share of the headroom a row may reach: CKKS's own error is far below the remaining 1 percent. */
export const HEADROOM_SHARE = 0.99;

/**
 * The largest slot value a depth-three square network's result can hold without wrapping: the data primes the three
 * rescales leave, over twice the final scale. `chain` is the coefficient modulus as SEAL builds it, the special prime
 * last; the first product is at 2^scaleBits and rescaled by the last data prime, the square by the one before, the
 * second product, at 2^scaleBits again, by the one before that. scripts/certify_square_logit_bound.py computes the same
 * exactly, and tests/test_r86_square_logit_bound.py pins both sets' values.
 */
export function squareHeadroom(chain: number[], scaleBits: number): number {
  const data = chain.slice(0, -1), L = data.length;
  if (L < 4) throw new Error(`a depth-three network needs at least four data primes, not ${L}`);
  const d = Math.pow(2, scaleBits);
  const s1 = (d * d) / data[L - 1], s2 = (s1 * s1) / data[L - 2], s3 = (s2 * d) / data[L - 3];
  let left = 1;
  for (let i = 0; i < L - 3; i++) left *= data[i];
  return left / (2 * s3);
}

function check(w: SquareTabWeights): void {
  const nOut = Array.isArray(w.b2) ? w.b2.length : 0;
  if (w.kind !== "dense-bn-square-dense" || w.w1.length !== w.width || w.w1.some((row) => row.length !== w.n_in)
      || w.b1.length !== w.width || nOut < 2 || w.w2.length !== nOut || w.w2.some((row) => row.length !== w.width)
      || !Array.isArray(w.classes) || w.classes.length !== nOut || w.centre.length !== w.n_in || w.scale.length !== w.n_in) {
    throw new Error("these weights are not a tabular square network's layout (dense, square, dense to two or more classes)");
  }
}

let _seal: Promise<any> | null = null;
function sealModule(): Promise<any> {
  if (!_seal) {
    _seal = (async () => {
      const SEAL = (await import("node-seal/throws")).default;
      return SEAL({ locateFile: (path: string) => (path.endsWith(".wasm") ? sealWasmUrl : path) });
    })();
  }
  return _seal;
}

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : NaN;
};

/**
 * `rows` scaled rows (flat, row-major, n_in a row) under one parameter set. `progress(done, total)` is called after each
 * block. Returns the decrypted and the plaintext logits of every row and the cost of a full block.
 */
export async function runSquareTabular(w: SquareTabWeights, z: ArrayLike<number>, rows: number, set: string,
                                       progress?: (done: number, total: number) => void,
                                       opts: SquareTabOptions = {}): Promise<SquareTabRun> {
  check(w);
  const nOut = w.b2.length;
  const p = w.ckks[set];
  if (!p) throw new Error(`no parameter set ${set} in these weights`);
  if (z.length < rows * w.n_in) throw new Error(`${z.length} values for ${rows} rows of ${w.n_in}`);
  const seal = await sealModule();
  const slots = p.N / 2, delta = Math.pow(2, p.scale_bits);
  // About 0.6 GB of input ciphertexts a group, well inside wasm's 4 GB: 114 inputs x (2 x N x 4 limbs x 8 bytes) a block.
  const group = Math.max(1, Math.floor(6.0e8 / (w.n_in * 2 * p.N * (p.coeff_mod_bits.length - 1) * 8)));
  const live: { delete(): void }[] = [];
  const keep = <T extends { delete(): void }>(o: T) => { live.push(o); return o; };
  let groupLive: { delete(): void }[] = [];
  const temp = <T extends { delete(): void }>(o: T) => { groupLive.push(o); return o; };
  const free = (o: { delete(): void } | null) => { if (o) { try { o.delete(); } catch { /* already freed */ } } };
  try {
    const tk = performance.now();
    const parms = keep(new seal.EncryptionParameters(seal.SchemeType.ckks));
    parms.setPolyModulusDegree(p.N);
    const chain = keep(seal.CoeffModulus.Create(p.N, Int32Array.from(p.coeff_mod_bits)));
    parms.setCoeffModulus(chain);
    const context = keep(new seal.SEALContext(parms, true, seal.SecLevelType.tc128));
    if (!context.parametersSet()) throw new Error(`SEAL rejected N = ${p.N} with ${p.coeff_mod_bits.join("+")} bits`);
    const keyGen = keep(new seal.KeyGenerator(context));
    const pk = keep(keyGen.createPublicKey()), sk = keep(keyGen.secretKey());
    const relin = keep(keyGen.createRelinKeys());
    const keyBytes = pk.saveToArray(seal.ComprModeType.none).length + relin.saveToArray(seal.ComprModeType.none).length;
    const encoder = keep(new seal.CKKSEncoder(context));
    const encryptor = keep(new seal.Encryptor(context, pk));
    const decryptor = keep(new seal.Decryptor(context, sk));
    const ev = keep(new seal.Evaluator(context));
    const keyMs = performance.now() - tk;

    const constant = (v: number) => new Float64Array(slots).fill(v);
    /** A constant at a ciphertext's level and exact scale (for an addition), or at scale `at` (for a product). */
    const plainAt = (v: number, like: any, at: number) => {
      const out = new seal.Plaintext();
      encoder.encode(constant(v), at, out);
      ev.plainModSwitchToInplace(out, like.parmsId());
      return out;
    };

    // The client's rows in the clear and what the chain leaves, before anything is encrypted.
    const headroom = squareHeadroom(Array.from({ length: chain.size() }, (_, i) => Number(chain.get(i).value())), p.scale_bits);
    const offset = Array.from({ length: nOut }, (_, c) => w.b2[c] + w.w1.reduce((a, row, k) => (row.every((v) => v === 0) ? a + w.w2[c][k] * w.b1[k] ** 2 : a), 0));
    const plain = new Float64Array(rows * nOut);
    let rowsOverHeadroom = 0, largest = 0;
    for (let r = 0; r < rows; r++) {
      const ref = plainLogits(w, z, r * w.n_in);
      let over = false;
      for (let c = 0; c < nOut; c++) {
        plain[nOut * r + c] = ref[c];
        const m = Math.max(Math.abs(ref[c]), Math.abs(ref[c] - offset[c]));
        largest = Math.max(largest, m);
        if (m >= HEADROOM_SHARE * headroom) over = true;
      }
      if (over) rowsOverHeadroom++;
    }
    if (rowsOverHeadroom > 0 && opts.refuseOverHeadroom) {
      throw new Error(`${rowsOverHeadroom} of ${rows} rows reach ${HEADROOM_SHARE * 100} percent of what parameter set ${set} `
        + `leaves after the last rescale (${headroom.toFixed(2)}; the largest value is ${largest.toFixed(1)}): CKKS would `
        + "wrap their logits, so nothing was encrypted");
    }
    const nBlocks = Math.ceil(rows / slots);
    const logits = new Float64Array(rows * nOut);
    const enc: number[] = [], evalMs: number[] = [], dec: number[] = [];
    let upBytes = 0, downBytes = 0, blocksDone = 0;
    for (let g0 = 0; g0 < nBlocks; g0 += group) {
      const blocks = Array.from({ length: Math.min(group, nBlocks - g0) }, (_, i) => g0 + i);
      // The client: each input of each block, one row a slot.
      let t = performance.now();
      const inputs = blocks.map((b) => {
        const lo = b * slots, hi = Math.min(rows, lo + slots);
        return Array.from({ length: w.n_in }, (_, j) => {
          const v = new Float64Array(slots);
          for (let r = lo; r < hi; r++) v[r - lo] = Number(z[r * w.n_in + j]);
          const pt = new seal.Plaintext();
          encoder.encode(v, delta, pt);
          const ct = temp(new seal.Ciphertext());
          encryptor.encrypt(pt, ct);
          free(pt);
          if (b === blocks[0] && b === 0 && j === 0) upBytes = ct.saveToArray(seal.ComprModeType.none).length;
          return ct;
        });
      });
      enc.push((performance.now() - t) / blocks.length);

      // The evaluator: each hidden unit for every block of the group, its weights encoded once for the group.
      t = performance.now();
      const acc: (any | null)[][] = blocks.map(() => new Array(nOut).fill(null));
      for (let k = 0; k < w.width; k++) {
        const h: any[] = blocks.map(() => null);
        for (let j = 0; j < w.n_in; j++) {
          const c = w.w1[k][j];
          if (c === 0) continue;
          const wp = plainAt(c, inputs[0][j], delta);
          for (let g = 0; g < blocks.length; g++) {
            if (h[g] === null) {
              h[g] = new seal.Ciphertext();
              ev.multiplyPlain(inputs[g][j], wp, h[g]);
            } else {
              const prod = new seal.Ciphertext();
              ev.multiplyPlain(inputs[g][j], wp, prod);
              ev.add(h[g], prod, h[g]);
              free(prod);
            }
          }
          free(wp);
        }
        if (h[0] === null) continue;                     // a unit with no weight: its square is b1^2, folded below
        for (const x of h) ev.rescaleToNextInplace(x);
        const bp = plainAt(w.b1[k], h[0], h[0].scale());
        const sq: any[] = h.map((x) => {
          ev.addPlain(x, bp, x);
          const s = new seal.Ciphertext();
          ev.square(x, s);
          ev.relinearizeInplace(s, relin);
          ev.rescaleToNextInplace(s);
          free(x);
          return s;
        });
        free(bp);
        for (let c = 0; c < nOut; c++) {
          const vp = plainAt(w.w2[c][k], sq[0], delta);
          for (let g = 0; g < blocks.length; g++) {
            if (acc[g][c] === null) {
              acc[g][c] = temp(new seal.Ciphertext());
              ev.multiplyPlain(sq[g], vp, acc[g][c]);
            } else {
              const prod = new seal.Ciphertext();
              ev.multiplyPlain(sq[g], vp, prod);
              ev.add(acc[g][c], prod, acc[g][c]);
              free(prod);
            }
          }
          free(vp);
        }
        for (const s of sq) free(s);
      }
      // A unit with no weights contributes w2[c][k] * b1[k]^2, a constant.
      for (let g = 0; g < blocks.length; g++) {
        for (let c = 0; c < nOut; c++) {
          ev.rescaleToNextInplace(acc[g][c]);
          const op = plainAt(offset[c], acc[g][c], acc[g][c].scale());
          ev.addPlain(acc[g][c], op, acc[g][c]);
          free(op);
        }
      }
      evalMs.push((performance.now() - t) / blocks.length);
      if (g0 === 0) downBytes = acc[0][0].saveToArray(seal.ComprModeType.none).length * nOut;

      // The client: decrypt the logits of each block, one ciphertext a class.
      t = performance.now();
      for (let g = 0; g < blocks.length; g++) {
        const lo = blocks[g] * slots, hi = Math.min(rows, lo + slots);
        for (let c = 0; c < nOut; c++) {
          const pt = new seal.Plaintext();
          decryptor.decrypt(acc[g][c], pt);
          const vals: Float64Array = encoder.decodeFloat64(pt);
          free(pt);
          for (let r = lo; r < hi; r++) logits[nOut * r + c] = vals[r - lo];
        }
      }
      dec.push((performance.now() - t) / blocks.length);
      for (const o of groupLive.reverse()) free(o);
      groupLive = [];
      blocksDone += blocks.length;
      progress?.(blocksDone, nBlocks);
    }

    let maxAbsError = 0, decisionsDiffer = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < nOut; c++) maxAbsError = Math.max(maxAbsError, Math.abs(logits[nOut * r + c] - plain[nOut * r + c]));
      if (argmaxAt(logits, nOut * r, nOut) !== argmaxAt(plain, nOut * r, nOut)) decisionsDiffer++;
    }
    return {
      set, rows, blocks: nBlocks, logits, plain, maxAbsError, decisionsDiffer, keyMs, keyBytes, headroom, rowsOverHeadroom,
      per_block: { rows: slots, encrypt_ms: median(enc), evaluate_ms: median(evalMs), decrypt_ms: median(dec),
                   ciphertexts: { input: w.n_in, output: nOut }, bytes: { input: upBytes * w.n_in, output: downBytes } },
    };
  } finally {
    for (const o of groupLive.reverse()) free(o);
    for (const o of live.reverse()) free(o);
  }
}


/** One run over many raw rows: each worker's block, put back in row order. */
export interface SquareTabBatch {
  set: string; rows: number; blocks: number;
  /** Row-major, one a class in `classes`' order (finance: [2 r] licit, [2 r + 1] laundering): decrypted, and in the
   *  clear in float64. */
  logits: Float64Array; plain: Float64Array;
  maxAbsError: number; decisionsDiffer: number;
  /** The slowest worker's time from its key generation to its last decryption, and its key generation alone. */
  totalMs: number; keyMs: number; keyBytes: number;
  per_block: SquareTabRun["per_block"];
  /** Where it ran, for the caption: "a Web Worker", "2 Web Workers at once", or "the calling thread". */
  ranIn: string;
  /** The set's headroom (`squareHeadroom`); every row stayed below HEADROOM_SHARE of it, or the run would have stopped. */
  headroom: number;
}

/** How many blocks run at once: half the logical cores, at most four, never more than the blocks; one below 8 GB. */
export function tabularPoolSize(blocks: number, logicalCores: number, deviceMemoryGb?: number): number {
  if (deviceMemoryGb != null && deviceMemoryGb < 8) return 1;
  return Math.max(1, Math.min(blocks, 4, Math.floor(logicalCores / 2)));
}

/** The raw rows under CKKS, a block of N / 2 rows to a Web Worker, as the finance page runs the square network. Every
 *  block refuses rows that would reach the set's headroom, so a page never shows a wrapped logit. */
export async function runSquareTabularOffThread(w: SquareTabWeights, rows: number[][], set: string,
                                                onBlock?: (done: number, total: number) => void): Promise<SquareTabBatch> {
  const p = w.ckks[set];
  if (!p) throw new Error(`parameter set ${set} is not one these weights offer`);
  const slots = p.N / 2, nOut = w.b2.length;
  const blocks: number[][][] = [];
  for (let i = 0; i < rows.length; i += slots) blocks.push(rows.slice(i, i + slots));
  type Part = { run: SquareTabRun; totalMs: number };
  let parts: Part[];
  let ranIn: string;
  if (typeof window === "undefined" || typeof Worker === "undefined") {
    parts = [];
    for (const block of blocks) {
      const z = new Float64Array(block.length * w.n_in);
      block.forEach((x, i) => z.set(scaleRow(w, x), i * w.n_in));
      const t0 = performance.now();
      parts.push({ run: await runSquareTabular(w, z, block.length, set, () => {}, { refuseOverHeadroom: true }),
                   totalMs: performance.now() - t0 });
      onBlock?.(parts.length, blocks.length);
    }
    ranIn = "the calling thread";
  } else {
    const n = tabularPoolSize(blocks.length, navigator.hardwareConcurrency || 1,
                              (navigator as { deviceMemory?: number }).deviceMemory);
    parts = new Array(blocks.length);
    let next = 0, finished = 0;
    // Vite bundles the worker from exactly this form: `new URL(...)` written inside `new Worker(...)`.
    const workers = Array.from({ length: n },
      () => new Worker(new URL("./clientFHESquareTabular.worker.ts", import.meta.url), { type: "module" }));
    try {
      await Promise.all(workers.map((worker) => (async () => {
        while (next < blocks.length) {
          const k = next++;
          parts[k] = await new Promise<Part>((resolve, reject) => {
            worker.onmessage = (e: MessageEvent<{ ok: boolean; run?: SquareTabRun; totalMs?: number; error?: string }>) => {
              if (e.data.ok && e.data.run) resolve({ run: e.data.run, totalMs: e.data.totalMs ?? 0 });
              else reject(new Error(`in its worker: ${e.data.error ?? "no result"}`));
            };
            worker.onerror = (e) => reject(new Error(`its worker failed: ${e.message || "the worker could not be loaded"}`));
            worker.onmessageerror = () => reject(new Error("its worker's result could not be read back"));
            worker.postMessage({ id: k + 1, rows: blocks[k], weights: w, set, refuseOverHeadroom: true });
          });
          onBlock?.(++finished, blocks.length);
        }
      })()));
    } finally {
      // Every worker, also one still running when another failed: each frees its own wasm heap.
      for (const worker of workers) worker.terminate();
    }
    ranIn = workers.length === 1 ? "a Web Worker" : `${workers.length} Web Workers at once`;
  }
  const logits = new Float64Array(rows.length * nOut), plain = new Float64Array(rows.length * nOut);
  let at = 0;
  for (const { run } of parts) {
    logits.set(run.logits, at);
    plain.set(run.plain, at);
    at += run.rows * nOut;
  }
  const first = parts[0].run;
  return {
    set, rows: rows.length, blocks: parts.length, logits, plain,
    maxAbsError: Math.max(...parts.map((q) => q.run.maxAbsError)),
    decisionsDiffer: parts.reduce((a, q) => a + q.run.decisionsDiffer, 0),
    totalMs: Math.max(...parts.map((q) => q.totalMs)), keyMs: Math.max(...parts.map((q) => q.run.keyMs)),
    keyBytes: first.keyBytes, per_block: first.per_block, ranIn, headroom: first.headroom,
  };
}
