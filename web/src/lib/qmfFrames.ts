// Quantum-memory-free QSDC's frames and key pool, as bookkeeping on synthetic loss series (QSDC extension C).
//
// Zhang et al., Light Sci. Appl. 11, 83 (2022; CC BY 4.0): frame i fixes k_i and n_i from the PREVIOUS frame's values,
// (11) k_i/n_i <= l/n_i - I_{i-1}(A:E) and (12) l/n_i <= I_{i-1}(A:B); a preparing frame adds key, a communication frame
// spends pool key on a one-time pad; the series stops only where I_{i-1}(A:B) <= I_{i-1}(A:E). Inferred or assumed: the
// gain and gap (qmfQsdc.ts), the communication state's key length, frame 0's pilot, error rates linear in loss between
// Table 1's rows and an ideal code. No frame is measured. The Python twin is src/qsh/qkd/qmf_frames.py.
// Pre-registered in references/satellite-qsdc-qmf-frames-preregistration.md.

import { binaryEntropy, gainBob, gap } from "./qmfQsdc";

export const FRAME_BITS = 10_000;
export const FRAMES = 40;
export const ROW_LOW: readonly [number, number, number] = [6.0, 0.001, 0.0003];
export const ROW_HIGH: readonly [number, number, number] = [15.8, 0.025, 0.0004];

/** ASSUMED: e_x and e_z linear in loss between Table 1's rows, held at the nearer row outside them. */
export function errorRates(lossDb: number): [number, number] {
  const [l0, x0, z0] = ROW_LOW;
  const [l1, x1, z1] = ROW_HIGH;
  const t = Math.min(1.0, Math.max(0.0, (lossDb - l0) / (l1 - l0)));
  return [x0 + t * (x1 - x0), z0 + t * (z1 - z0)];
}

/** Per pulse: I(A:B) = Q_Bob [1 - h(e_x)] and I(A:E) = g Q_Bob h(e_z). */
export function informations(lossDb: number): [number, number] {
  const [eX, eZ] = errorRates(lossDb);
  const qBob = gainBob(lossDb);
  return [qBob * (1.0 - binaryEntropy(eX)), gap(lossDb) * qBob * binaryEntropy(eZ)];
}

export type SeriesName = "flat" | "worse" | "better";

/** The three pre-registered loss series, in dB. */
export function series(name: SeriesName, frames: number = FRAMES): number[] {
  const last = frames - 1;
  const out: number[] = [];
  for (let i = 0; i < frames; i++) {
    if (name === "flat") out.push(6.0);
    else if (name === "worse") out.push(6.0 + (12.0 * i) / last);
    else out.push(18.0 - (12.0 * i) / last);
  }
  return out;
}

export interface Frame {
  index: number; lossDb: number; state: "preparing" | "communication" | "stopped"; n: number; k: number; decoded: boolean;
  deliveredBits: number; keyUsedBits: number; keyAddedBits: number; poolBeforeBits: number; poolAfterBits: number;
  iAb: number; iAe: number; iAbPrevious: number; iAePrevious: number; leakageBits: number; budgetBits: number;
  eq11FailsAtOwnValue: boolean; eq12FailsAtOwnValue: boolean;
}

/** Every frame of one series, in order. */
export function run(losses: number[], frameBits: number = FRAME_BITS): Frame[] {
  let pool = 0;
  let previous = informations(losses[0]);
  let stopped = false;
  const out: Frame[] = [];
  losses.forEach((lossDb, index) => {
    const current = informations(lossDb);
    if (stopped || previous[0] <= previous[1]) {
      stopped = true;
      out.push({ index, lossDb, state: "stopped", n: 0, k: 0, decoded: false, deliveredBits: 0, keyUsedBits: 0, keyAddedBits: 0,
        poolBeforeBits: pool, poolAfterBits: pool, iAb: current[0], iAe: current[1], iAbPrevious: previous[0], iAePrevious: previous[1],
        leakageBits: 0.0, budgetBits: 0, eq11FailsAtOwnValue: false, eq12FailsAtOwnValue: false });
      return;
    }
    const n = Math.ceil(frameBits / previous[0]);
    const k = Math.max(0, Math.floor(frameBits - n * previous[1]));
    const communication = k > 0 && pool >= k;
    const decoded = frameBits / n <= current[0];
    const used = communication ? k : 0;
    const delivered = communication && decoded ? k : 0;
    const added = decoded ? Math.max(0, Math.floor(frameBits - n * current[1])) : 0;
    const before = pool;
    pool = pool - used + added;
    const leakage = n * current[1];
    const budget = frameBits - k;
    out.push({ index, lossDb, state: communication ? "communication" : "preparing", n, k, decoded, deliveredBits: delivered,
      keyUsedBits: used, keyAddedBits: added, poolBeforeBits: before, poolAfterBits: pool, iAb: current[0], iAe: current[1],
      iAbPrevious: previous[0], iAePrevious: previous[1], leakageBits: leakage, budgetBits: budget,
      eq11FailsAtOwnValue: communication && leakage > budget, eq12FailsAtOwnValue: !decoded });
    previous = current;
  });
  return out;
}
