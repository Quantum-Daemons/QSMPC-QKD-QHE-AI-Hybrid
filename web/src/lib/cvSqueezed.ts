// Squeezed-light direct communication under a passive eavesdropper: Zaunders et al.'s closed forms (QSDC extension A).
//
// Zaunders et al., arXiv:2612.07575 (2026; CC BY 4.0): equations (4), (5), (6), (32) and (33), the apparent capacity of
// uncorrelated finite records, and the gate on the shot-noise level of Alice's record (the authors' partial check). The model
// is passive only, the paper's loss came from a variable attenuator, and a loss above its highest measured 27.14 dB is refused.
// The Python twin is src/qsh/qkd/cv_squeezed.py; this file follows its steps in the same order. Pre-registered in
// references/satellite-qsdc-zaunders-preregistration.md.

export const EPSILON = 1e-9;
export const HIGHEST_MEASURED_LOSS_DB = 27.14;
export const GATE_SIGMAS = 5.0;

const HALF_LOG_TWO_PI = 0.5 * Math.log(2.0 * Math.PI);

export class Refused extends Error {}

/** ln Gamma(x) for x > 0: Stirling's series from 15 up, the recurrence below it (the Python twin is the same). */
export function logGamma(x: number): number {
  if (!(x > 0) || !Number.isFinite(x)) throw new Refused(`logGamma needs a finite positive argument, not ${x}`);
  let shift = 0.0;
  while (x < 15.0) {
    shift += Math.log(x);
    x += 1.0;
  }
  const inv = 1.0 / x;
  const inv2 = inv * inv;
  const series = inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 / 1680.0)));
  return (x - 0.5) * Math.log(x) - x + HALF_LOG_TWO_PI + series - shift;
}

const logChoose = (n: number, k: number) => logGamma(n + 1.0) - logGamma(k + 1.0) - logGamma(n - k + 1.0);

function checkEta(eta: number): void {
  if (!(Number.isFinite(eta) && eta > 0.0 && eta <= 1.0)) throw new Refused(`the transmission must lie in (0, 1], not ${eta}`);
}

function checkEps(eps: number): void {
  if (!(Number.isFinite(eps) && eps > 0.0 && eps < 1.0)) throw new Refused(`epsilon must lie in (0, 1), not ${eps}`);
}

/** e^{-4r} for a squeezing of `squeezingDb` dB (the paper defines V_sqz = e^{-4r}). */
export function vSqz(squeezingDb: number): number {
  if (!(Number.isFinite(squeezingDb) && squeezingDb > 0.0)) throw new Refused(`the squeezing must be above 0 dB, not ${squeezingDb}`);
  return 10.0 ** (-squeezingDb / 10.0);
}

/** Equation (4): I(B:A) = -1/2 log2[1 - eta (1 - e^{-4r})], in bits per channel use. */
export function mutualInformation(eta: number, squeezingDb: number): number {
  checkEta(eta);
  return -0.5 * Math.log2(1.0 - eta * (1.0 - vSqz(squeezingDb)));
}

/** Equation (5): e_C = (1/pi) arccos sqrt(eta (1 - e^{-4r})). */
export function bitError(eta: number, squeezingDb: number): number {
  checkEta(eta);
  return Math.acos(Math.sqrt(eta * (1.0 - vSqz(squeezingDb)))) / Math.PI;
}

export function binaryEntropy(p: number): number {
  if (!(p >= 0.0 && p <= 1.0)) throw new Refused(`a probability must lie in [0, 1], not ${p}`);
  if (p === 0.0 || p === 1.0) return 0.0;
  return -p * Math.log2(p) - (1.0 - p) * Math.log2(1.0 - p);
}

/** Equation (6): C_B = 1 - H(e_C). */
export const capacity = (eC: number): number => 1.0 - binaryEntropy(eC);

/** The e_C in [0, 1/2] at which equation (6) gives capacity `c`, by bisection to 1e-15. */
export function bitErrorFromCapacity(c: number): number {
  if (!(Number.isFinite(c) && c >= 0.0 && c <= 1.0)) throw new Refused(`a capacity must lie in [0, 1], not ${c}`);
  let lo = 0.0;
  let hi = 0.5;
  while (hi - lo > 1e-15) {
    const mid = 0.5 * (lo + hi);
    if (capacity(mid) > c) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** The left side of equation (32): a majority vote over an odd repetition of length nC errs with this probability. */
export function majorityError(nC: number, eC: number): number {
  if (!Number.isInteger(nC) || nC < 1 || nC % 2 === 0) throw new Refused(`the repetition length must be odd and positive, not ${nC}`);
  if (!(eC >= 0.0 && eC < 0.5)) throw new Refused(`no repetition code reaches a bit-error rate of ${eC}`);
  if (eC === 0.0) return 0.0;
  const j0 = (nC + 1) / 2;
  const logFirst = logChoose(nC, j0) + j0 * Math.log(eC) + (nC - j0) * Math.log1p(-eC);
  const odds = eC / (1.0 - eC);
  let total = 1.0;
  let term = 1.0;
  let j = j0;
  while (j < nC) {
    term *= ((nC - j) / (j + 1.0)) * odds;
    total += term;
    j += 1;
    if (term < 1e-17 * total) break;
  }
  return Math.exp(logFirst) * total;
}

/** Equation (32): the smallest odd nC whose majority vote errs with probability at most `eps`. */
export function smallestOddRepetition(eC: number, eps: number = EPSILON): number {
  checkEps(eps);
  if (!(eC >= 0.0 && eC < 0.5)) throw new Refused(`no repetition code reaches a bit-error rate of ${eC}`);
  if (majorityError(1, eC) <= eps) return 1;
  let lo = 0;
  let hi = 1;
  while (majorityError(2 * hi + 1, eC) > eps) {
    lo = hi;
    hi = 2 * hi;
  }
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (majorityError(2 * mid + 1, eC) <= eps) hi = mid;
    else lo = mid;
  }
  const nC = 2 * hi + 1;
  if (!(majorityError(nC, eC) <= eps && eps < majorityError(nC - 2, eC))) throw new Error(`the odd-length search did not settle at ${nC}`);
  return nC;
}

/** The left side of equation (33): P(x < nC) + P(x > n - nC) for x ~ Bin(n, 1/2), equal to 2 P(x <= nC - 1). */
export function blockFailure(n: number, nC: number): number {
  if (nC < 1 || n < 2 * nC) throw new Refused(`a block of ${n} bits cannot hold ${nC} of each value`);
  const k = nC - 1;
  const logFirst = logChoose(n, k) - n * Math.log(2.0);
  let total = 1.0;
  let term = 1.0;
  let j = k;
  while (j > 0) {
    term *= j / (n - j + 1.0);
    total += term;
    j -= 1;
    if (term < 1e-17 * total) break;
  }
  return 2.0 * Math.exp(logFirst) * total;
}

/** Equation (33): the smallest block n holding every value at least nC times, except with probability eps. */
export function blockSize(nC: number, eps: number = EPSILON): number {
  checkEps(eps);
  let lo = 2 * nC - 1;
  let hi = 2 * nC;
  let step = 1;
  while (blockFailure(hi, nC) > eps) {
    lo = hi;
    hi = hi + step;
    step = 2 * step;
  }
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (blockFailure(mid, nC) <= eps) hi = mid;
    else lo = mid;
  }
  if (!(blockFailure(hi, nC) <= eps && (hi === 2 * nC || blockFailure(hi - 1, nC) > eps))) throw new Error(`the block search did not settle at ${hi}`);
  return hi;
}

/** The expected capacity measured between two uncorrelated records of N samples: about 1/(2 N ln 2). */
export function apparentCapacity(nSamples: number): number {
  if (nSamples < 2) throw new Refused("an apparent capacity needs at least two samples");
  return 1.0 / (2.0 * nSamples * Math.log(2.0));
}

export interface GateResult { passed: boolean; samples: number; variance: number; halfWidth: number }

/** The authors' partial check: the record, in shot-noise units, must sit at the shot-noise level. Not a security proof. */
export function shotNoiseGate(record: ArrayLike<number>): GateResult {
  const n = record.length;
  if (n < 2) throw new Refused("the gate needs at least two samples");
  let sum = 0.0;
  for (let i = 0; i < n; i++) sum += record[i];
  const mean = sum / n;
  let ss = 0.0;
  for (let i = 0; i < n; i++) ss += (record[i] - mean) * (record[i] - mean);
  const variance = ss / (n - 1);
  const halfWidth = GATE_SIGMAS * Math.sqrt(2.0 / (n - 1));
  return { passed: Math.abs(variance - 1.0) <= halfWidth, samples: n, variance, halfWidth };
}

export interface Point {
  lossDb: number; squeezingDb: number; eta: number; mutualInformation: number; bitError: number; capacity: number;
  repetitionLength: number; blockSize: number; effectiveRate: number;
}

/** Every closed form at one loss, refused above the paper's highest measured loss. */
export function point(lossDb: number, squeezingDb: number, eps: number = EPSILON): Point {
  if (!(Number.isFinite(lossDb) && lossDb >= 0.0 && lossDb <= HIGHEST_MEASURED_LOSS_DB)) {
    throw new Refused(`${lossDb} dB lies outside the paper's measured losses (up to ${HIGHEST_MEASURED_LOSS_DB} dB)`);
  }
  const eta = 10.0 ** (-lossDb / 10.0);
  const eC = bitError(eta, squeezingDb);
  const nC = smallestOddRepetition(eC, eps);
  const n = blockSize(nC, eps);
  return { lossDb, squeezingDb, eta, mutualInformation: mutualInformation(eta, squeezingDb), bitError: eC, capacity: capacity(eC),
    repetitionLength: nC, blockSize: n, effectiveRate: 1.0 / n };
}
