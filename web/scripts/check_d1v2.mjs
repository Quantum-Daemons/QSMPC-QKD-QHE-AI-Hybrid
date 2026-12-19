/**
 * D1 v2's card helpers do what the card says they do (Round 86, batch 45).
 *
 * WHY THIS EXISTS
 *
 * The card (the owner's choices of 2026-11-26 and 2026-12-13) reads maps pooled to 128 bins from a binary file,
 * evaluates the twelve windows' linear models as one block-diagonal map under CKKS, and draws a classical-MDS
 * illustration from an ASSUMED contact-to-distance conversion. Each of those is a place a silent error would draw a
 * wrong picture: a half-float decoded wrongly, a triangle filled in the wrong order, a window's coefficients put
 * against another window's counts, or an MDS that finds the most negative eigenvalue instead of the largest. The
 * card was off until 2026-12-19 (nothing AkitaV2-derived was published before then) and is on since that day.
 *
 * What this asserts, on synthetic data only (no AkitaV2 output):
 *   1. half floats decode exactly for the cases the file uses (normal, subnormal, signed, infinite, NaN);
 *   2. the upper triangle is filled in numpy's triu_indices order and the matrix is symmetric;
 *   3. an int8 difference map multiplies by its scale and keeps -128 as missing;
 *   4. the block-diagonal map gives each window's own W.x + b, and nothing from another window;
 *   5. classical MDS recovers points it is given exact distances for (pairwise distances back within 1e-6);
 *   6. the card is on since 2026-12-19, the day the owner gave the authors: D1V2_PUBLISHED is true, so the card shows
 *      without the preview switch (it was false, and the card off, before that day).
 *
 * HOW IT LOADS THE TS: esbuild bundles the module to a temp ESM file, as check_calibration.mjs does.
 *
 * Run: npm run check:d1v2
 */
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const failures = [];
const check = (name, ok, detail) => { if (!ok) failures.push(`${name}: ${detail}`); };

const dir = mkdtempSync(join(tmpdir(), "qsh-d1v2-"));
const entry = join(dir, "entry.ts");
writeFileSync(entry, `export * from ${JSON.stringify(join(WEB, "src/lib/d1v2"))};\n`);
const out = join(dir, "bundle.mjs");
execFileSync("npx", ["esbuild", entry, "--bundle", "--format=esm", "--platform=node",
                     `--outfile=${out}`, "--log-level=error"], { cwd: WEB, stdio: "pipe" });
const m = await import(`file://${out}`);
rmSync(dir, { recursive: true, force: true });

// 1. Half floats.
for (const [h, v] of [[0x3c00, 1], [0xc000, -2], [0x3555, 0.333251953125], [0x0001, 2 ** -24], [0x7bff, 65504],
                      [0x0000, 0]]) {
  check("half", m.halfToFloat(h) === v, `0x${h.toString(16)} decoded to ${m.halfToFloat(h)}, not ${v}`);
}
check("half", m.halfToFloat(0x7c00) === Infinity && m.halfToFloat(0xfc00) === -Infinity, "infinities");
check("half", Number.isNaN(m.halfToFloat(0x7e00)), "NaN");

// 2. The triangle's order, numpy's: (0,0) (0,1) (0,2) (1,1) (1,2) (2,2).
{
  const full = m.fromUpper([1, 2, 3, 4, 5, 6], 3);
  const want = [1, 2, 3, 2, 4, 5, 3, 5, 6];
  check("triangle", [...full].every((v, i) => v === want[i]), `got ${[...full]}`);
  let threw = false;
  try { m.fromUpper([1, 2, 3], 3); } catch { threw = true; }
  check("triangle", threw, "a vector that is not a triangle of n was accepted");
}

// 3. An int8 difference map: q * scale, and -128 as missing.
{
  const q = new Int8Array([10, -128, -127, 0, 5, 127]);
  const buf = q.buffer.slice(0);
  const map = m.decodeEntry(buf, { window: 0, kind: "haplotype-minus-reference", offset: 0, length: 6, dtype: "int8",
                                   scale: 0.5 }, 3);
  check("int8", map[0] === 5 && Number.isNaN(map[1]) && map[2] === -63.5 && map[3 * 3 - 1] === 63.5,
        `got ${[...map]}`);
}

// 4. The block-diagonal map: each window's own W.x + b.
{
  const windows = [
    { variants: [{ coef: 2 }, { coef: -1 }], intercept: 0.5 },
    { variants: [{ coef: 3 }], intercept: -1 },
    { variants: [{ coef: 0.25 }, { coef: 0.5 }, { coef: 1 }], intercept: 0 },
  ];
  const person = { counts: [[1, 2], [2], [0, 1, 2]] };
  const { W, b, x } = m.blockModel(windows, person);
  const y = W.map((row, r) => row.reduce((a, w, i) => a + w * x[i], 0) + b[r]);
  const want = [2 * 1 - 1 * 2 + 0.5, 3 * 2 - 1, 0.5 * 1 + 1 * 2];
  check("block", W.length === 3 && W.every((r) => r.length === 6) && x.length === 6, `shapes ${W.length}x${W[0].length}`);
  check("block", y.every((v, i) => Math.abs(v - want[i]) < 1e-12), `got ${y}, want ${want}`);
}

// 5. Classical MDS on exact distances of known points comes back within 1e-6 (up to rotation and reflection).
{
  const n = 24;
  const pts = Array.from({ length: n }, (_, i) => [Math.cos(i / 3) * (1 + i / 30), Math.sin(i / 2.7) * 0.6 + i / 40]);
  const d = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) d[i * n + j] = Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]);
  const xy = m.classicalMds(d, n, 2, 2000);
  let worst = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    worst = Math.max(worst, Math.abs(Math.hypot(xy[i][0] - xy[j][0], xy[i][1] - xy[j][1]) - d[i * n + j]));
  }
  check("mds", worst < 1e-6, `distances off by up to ${worst}`);
}

// 5b. The assumed distances: symmetric, zero on the diagonal, decreasing in the predicted value.
{
  const mm = m.fromUpper([Number.NaN, 0, 1, Number.NaN, -1, Number.NaN], 3);
  const d = m.assumedDistances(mm, 3);
  check("assumed", d[0] === 0 && d[4] === 0 && d[8] === 0, "the diagonal is not zero");
  check("assumed", d[1] === d[3] && d[2] === d[6] && d[5] === d[7], "not symmetric");
  check("assumed", d[2] < d[1] && d[1] < d[5], "more predicted contact is not closer");
}

// 6. On since 2026-12-19 (the owner's choice of 2026-12-14). Before that day these two read false.
check("published", m.D1V2_PUBLISHED === true, "the card is not published");
check("published", m.d1v2CardEnabled() === true, "the card is off although it is published");

if (failures.length) {
  console.error(`check:d1v2 FAILED\n  ${failures.join("\n  ")}`);
  process.exit(1);
}
console.log("check_d1v2: OK (half floats, the triangle, int8 maps, the block-diagonal model, classical MDS, published since 2026-12-19)");
