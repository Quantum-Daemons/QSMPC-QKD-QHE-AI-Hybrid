// Two-way QSDC's secrecy capacity as Zhang et al. 2022 compute it (QSDC extension B).
//
// Zhang et al., Light Sci. Appl. 11, 83 (2022; CC BY 4.0), Eq. 10: C_s = Q_Bob [1 - h(e_x) - g h(e_z)], under collective
// attacks on single photons, asymptotic, no decoy states. Q_Bob = mu eta_Alice eta_Bob T^2 and g = 1 / (T eta_Bob) are
// INFERRED from the paper's Table 2, not stated. C_s <= 0 gives no rate. The page's two-way formula (Qi et al. 2019, Eq. 8)
// has Eve's term g h(e_x + e_z): the two are never drawn on one figure. The Python twin is src/qsh/qkd/qmf_qsdc.py.
// Pre-registered in references/satellite-qsdc-zhang2022-preregistration.md.

export const MU = 0.1;
export const ETA_ALICE = 0.398;
export const ETA_BOB = 0.275;
export const CLOCK_HZ = 50e6;

export class Refused extends Error {}

export interface Device { mu: number; etaAlice: number; etaBob: number }
export const DEVICE: Device = { mu: MU, etaAlice: ETA_ALICE, etaBob: ETA_BOB };

function checkDevice(d: Device): void {
  if (!(Number.isFinite(d.mu) && d.mu > 0.0)) throw new Refused(`the mean photon number must be positive, not ${d.mu}`);
  for (const [name, v] of [["etaAlice", d.etaAlice], ["etaBob", d.etaBob]] as const) {
    if (!(Number.isFinite(v) && v > 0.0 && v <= 1.0)) throw new Refused(`${name} must lie in (0, 1], not ${v}`);
  }
}

export function binaryEntropy(p: number): number {
  if (!(p >= 0.0 && p <= 1.0)) throw new Refused(`a probability must lie in [0, 1], not ${p}`);
  if (p === 0.0 || p === 1.0) return 0.0;
  return -p * Math.log2(p) - (1.0 - p) * Math.log2(1.0 - p);
}

function transmittance(lossDb: number): number {
  if (!(Number.isFinite(lossDb) && lossDb >= 0.0)) throw new Refused(`a channel loss must be finite and not negative, not ${lossDb}`);
  return 10.0 ** (-lossDb / 10.0);
}

function checkErrors(eX: number, eZ: number): void {
  for (const [name, e] of [["e_x", eX], ["e_z", eZ]] as const) {
    if (!(Number.isFinite(e) && e >= 0.0 && e <= 0.5)) throw new Refused(`${name} must lie in [0, 1/2], not ${e}`);
  }
}

/** INFERRED: Q_Bob = mu eta_Alice eta_Bob T^2 (the channel crossed twice). */
export function gainBob(lossDb: number, d: Device = DEVICE): number {
  checkDevice(d);
  const t = transmittance(lossDb);
  return d.mu * d.etaAlice * d.etaBob * t * t;
}

/** INFERRED: g = 1 / (T eta_Bob). */
export function gap(lossDb: number, d: Device = DEVICE): number {
  checkDevice(d);
  return 1.0 / (transmittance(lossDb) * d.etaBob);
}

/** Eq. 10, signed, in bits per pulse. */
export function secrecyCapacity(lossDb: number, eX: number, eZ: number, d: Device = DEVICE): number {
  checkErrors(eX, eZ);
  return gainBob(lossDb, d) * (1.0 - binaryEntropy(eX) - gap(lossDb, d) * binaryEntropy(eZ));
}

/** C_s times the clock, in bits per second; null where C_s <= 0. */
export function secureRateBound(lossDb: number, eX: number, eZ: number, d: Device = DEVICE, clockHz: number = CLOCK_HZ): number | null {
  const c = secrecyCapacity(lossDb, eX, eZ, d);
  return c > 0.0 ? c * clockHz : null;
}

/** The loss in dB at which C_s reaches zero, by bisection to 1e-9 dB. */
export function zeroCapacityLoss(eX: number, eZ: number, d: Device = DEVICE, lo0 = 0.0, hi0 = 60.0): number {
  let lo = lo0;
  let hi = hi0;
  if (!(secrecyCapacity(lo, eX, eZ, d) > 0.0 && secrecyCapacity(hi, eX, eZ, d) <= 0.0)) {
    throw new Refused(`C_s does not cross zero between ${lo} and ${hi} dB at e_x = ${eX}, e_z = ${eZ}`);
  }
  while (hi - lo > 1e-9) {
    const mid = 0.5 * (lo + hi);
    if (secrecyCapacity(mid, eX, eZ, d) > 0.0) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** The page's two-way form, for comparison only: 1 - h(e_x) - g h(e_x + e_z), with g = 10^(L/10) unless given. */
export function pageEq8Bracket(lossDb: number, eX: number, eZ: number, g?: number): number {
  checkErrors(eX, eZ);
  const gg = g ?? 10.0 ** (lossDb / 10.0);
  return 1.0 - binaryEntropy(eX) - gg * binaryEntropy(Math.min(0.5, eX + eZ));
}
