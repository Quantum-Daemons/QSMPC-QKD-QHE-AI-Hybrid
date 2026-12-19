// D1 v2's card (Round 86, batch 45): decoding the pooled maps, the twelve windows' linear model as one block-diagonal
// map for CKKS, and the classical-MDS illustration. The payload is written by scripts/data/build_d1v2_card.py. The owner's
// choice of 2026-12-12: nothing AkitaV2-derived was published before 2026-12-19; the card was off until that day, when
// `D1V2_PUBLISHED` turned it on (VITE_D1V2_CARD=1 was the local preview before it).

/** On since 2026-12-19, the day the owner gave the authors (the owner's choice of 2026-12-14), with the payload in
 *  web/public/data/genomics. */
export const D1V2_PUBLISHED = true;
export function d1v2CardEnabled(): boolean {
  // `env` is Vite's; the node checks bundle this file without it.
  return D1V2_PUBLISHED || (import.meta as { env?: Record<string, string | undefined> }).env?.VITE_D1V2_CARD === "1";
}
export const D1V2_PATH = "data/genomics/akita_v2_d1v2.json";

export interface D1v2Variant { pos: number; ref: string; alt: string; coef: number }
export interface D1v2Window {
  window: number; chr: string; start: number; end: number; input: [number, number]; model_fold: number;
  test_fold: number | null; candidates: number; qualifies: boolean; intercept: number; variants: D1v2Variant[];
  figures: { ref_alpha: number; ref_test_r2: number; ref_test_spearman: number; ref_super_population_r2: number;
             ref_best_single_r2: number; anc_test_r2: number; anc_super_population_r2: number; anc_best_single_r2: number };
}
export interface D1v2Person {
  id: string; super_population: string; counts: number[][]; label: number[]; prediction: number[]; showcase: boolean;
}
export interface D1v2MapEntry {
  window: number; kind: "reference" | "haplotype-minus-reference"; offset: number; length: number;
  dtype: "float16" | "int8"; person?: string; haplotype?: number; scale?: number;
}
export interface D1v2Payload {
  title: string; preregistration: { file: string; sha256: string };
  criteria: { criterion_1_met: boolean; qualifying_windows: number[]; card: boolean;
              ckks_python: { max_abs_error: number; individuals: number; outputs: number } };
  what_it_is: string; model_credit: string; data_credit: string;
  maps: { bins: number; pooled_from: number; pool: number; diagonal_offset: number; bin_bp: number; file: string;
          sha256: string; index: D1v2MapEntry[]; note: string };
  windows: D1v2Window[]; people: D1v2Person[];
}

/** IEEE half to float (no Float16Array in every browser the page supports). */
export function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? Number.NaN : s * Number.POSITIVE_INFINITY;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

/** The n x n symmetric matrix from its upper triangle, diagonal included, row by row (numpy's triu_indices order). */
export function fromUpper(values: ArrayLike<number>, n: number): Float64Array {
  if (values.length !== (n * (n + 1)) / 2) throw new Error(`${values.length} values is not the upper triangle of ${n}`);
  const m = new Float64Array(n * n);
  let k = 0;
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) { m[i * n + j] = values[k]; m[j * n + i] = values[k]; k++; }
  return m;
}

/** One map from the binary file: the reference in float16, a haplotype's difference in int8 times its scale. */
export function decodeEntry(buf: ArrayBuffer, e: D1v2MapEntry, n: number): Float64Array {
  const count = (n * (n + 1)) / 2;
  const out = new Float64Array(count);
  if (e.dtype === "float16") {
    const v = new DataView(buf, e.offset, e.length);
    for (let i = 0; i < count; i++) out[i] = halfToFloat(v.getUint16(2 * i, true));
  } else {
    const q = new Int8Array(buf, e.offset, e.length);
    for (let i = 0; i < count; i++) out[i] = q[i] === -128 ? Number.NaN : q[i] * (e.scale ?? 1);
  }
  return fromUpper(out, n);
}

/** The twelve windows' models as one block-diagonal linear map, and one person's input in the same order. */
export function blockModel(windows: D1v2Window[], person: D1v2Person): { W: number[][]; b: number[]; x: number[] } {
  const width = windows.reduce((a, w) => a + w.variants.length, 0);
  const W: number[][] = [], b: number[] = [], x: number[] = [];
  let off = 0;
  windows.forEach((w, r) => {
    const row = new Array(width).fill(0);
    w.variants.forEach((v, j) => { row[off + j] = v.coef; });
    W.push(row);
    b.push(w.intercept);
    x.push(...person.counts[r]);
    off += w.variants.length;
  });
  return { W, b, x };
}

/**
 * The MDS illustration's distances, ASSUMED: d = exp(-v / 3) for a predicted value v, so that more contact means
 * closer. Not a structure the model predicts: AkitaV2 predicts contacts, and any distance is a conversion chosen here.
 * Missing entries (the excluded band) take the mean of their row's finite distances; the diagonal is 0.
 */
export function assumedDistances(m: Float64Array, n: number): Float64Array {
  const d = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    let s = 0, c = 0;
    for (let j = 0; j < n; j++) {
      const v = m[i * n + j];
      if (i !== j && Number.isFinite(v)) { d[i * n + j] = Math.exp(-v / 3); s += d[i * n + j]; c++; } else d[i * n + j] = Number.NaN;
    }
    const fill = c ? s / c : 1;
    for (let j = 0; j < n; j++) if (i === j) d[i * n + j] = 0; else if (!Number.isFinite(d[i * n + j])) d[i * n + j] = fill;
  }
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {   // symmetric
    const a = (d[i * n + j] + d[j * n + i]) / 2; d[i * n + j] = a; d[j * n + i] = a;
  }
  return d;
}

/**
 * Classical MDS: the top `k` eigenvectors of the double-centred squared distances, by power iteration with deflation.
 * The matrix is shifted by a Gershgorin bound first, so the iteration finds the largest eigenvalues, not the largest in
 * magnitude (assumed distances need not be Euclidean, and negative eigenvalues are then possible).
 */
export function classicalMds(d: Float64Array, n: number, k = 2, iters = 400): number[][] {
  const B = new Float64Array(n * n);
  const rowMean = new Float64Array(n);
  let all = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const v = d[i * n + j] ** 2; B[i * n + j] = v; rowMean[i] += v / n; all += v / (n * n); }
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) B[i * n + j] = -0.5 * (B[i * n + j] - rowMean[i] - rowMean[j] + all);
  let shift = 0;
  for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += Math.abs(B[i * n + j]); shift = Math.max(shift, s); }
  for (let i = 0; i < n; i++) B[i * n + i] += shift;
  const coords: number[][] = Array.from({ length: n }, () => new Array(k).fill(0));
  for (let c = 0; c < k; c++) {
    let v = Float64Array.from({ length: n }, (_, i) => Math.sin(1 + i * (c + 1.7)));   // fixed start: the same picture each time
    let lambda = 0;
    for (let t = 0; t < iters; t++) {
      const w = new Float64Array(n);
      for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += B[i * n + j] * v[j]; w[i] = s; }
      let norm = 0;
      for (let i = 0; i < n; i++) norm += w[i] * w[i];
      norm = Math.sqrt(norm) || 1;
      lambda = w.reduce((a, x, i) => a + x * v[i], 0);
      v = w.map((x) => x / norm);
    }
    const scale = Math.sqrt(Math.max(lambda - shift, 0));
    for (let i = 0; i < n; i++) coords[i][c] = v[i] * scale;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) B[i * n + j] -= lambda * v[i] * v[j];   // deflate
  }
  return coords;
}
