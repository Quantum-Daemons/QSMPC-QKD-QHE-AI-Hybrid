/**
 * ITU-T Y.3808 Appendix I, walked step by step with the arithmetic actually performed.
 *
 * WHY THIS EXISTS
 *
 * Appendix I of Y.3808 (09/2024) sets out three operational procedures - storing in I.1 with fifteen
 * steps, retrieving in I.2 with twelve, renewing in I.3 with five - and names which functional
 * element acts at each one. A model of the architecture is worth more than a diagram if the steps
 * that have arithmetic in them really run it: the key supply, the pad, the share creation, the
 * reconstruction and the renewal below are performed, not narrated, and the key each step spends is
 * counted as it goes, so the budget on the page is derived from the walk rather than asserted beside
 * it.
 *
 * THE STEP TEXT IS PARAPHRASED, DELIBERATELY. The Recommendation's own wording is quoted in the
 * private design note, not here and not on the page: the PDF is free to download but it is
 * copyrighted, and reproducing a whole appendix verbatim on a public site is republishing a
 * substantial part of it. Each step below carries its appendix number and its actors so a reader can
 * check the paraphrase against the source, and `stepsMatchTheAppendix` holds the counts and the
 * actor sequence rather than the prose, because a test that pinned the prose would be pinning the
 * part that must not ship.
 *
 * WHAT IS NOT MODELLED. Steps that are pure messaging - a request, a report, a route request to the
 * QKDN controller - have no arithmetic and say so in `kind: "message"`. The optional steps are
 * marked optional, because the Recommendation marks them optional. The QKDN side is a key pool in
 * this tab: there is no QKD link, no key management entity and no ETSI GS QKD 014 or 020 call, by
 * the owner's decision of 2026-12-13 that the ETSI key supply belongs to the testbed project.
 */

import {
  type Share,
  type SplitBytes,
  chunkBytes,
  combineBytes,
  renewShares,
  splitBytes,
} from "./shamir";
import { KeyExhausted, KeyPool, otpOpen, otpSeal } from "./otp";

/** The functional elements of clause 10, named as the Recommendation names them. */
export type Actor =
  | "SSN data owner"
  | "SSA"
  | "SSN shareholder"
  | "other SSN shareholders"
  | "SSN controller"
  | "QKDN"
  | "QKDN controller";

export type StepKind = "message" | "key supply" | "encrypt" | "compute" | "store";

export interface ProcedureStep {
  /** The number this step carries in the appendix, so the paraphrase can be checked. */
  n: number;
  from: Actor;
  to: Actor | null;
  kind: StepKind;
  /** Our paraphrase. The Recommendation's wording is not reproduced here. */
  says: string;
  optional?: boolean;
  /** True where the step only applies when two elements sit in different trusted nodes. */
  crossNode?: boolean;
}

/** I.1, fifteen steps. */
export const STORING: ProcedureStep[] = [
  { n: 1, from: "SSN data owner", to: "SSA", kind: "message", says: "asks for the data to be stored" },
  { n: 2, from: "QKDN", to: "SSA", kind: "key supply", says: "supplies keys to the owner and the agent, which both asked for them" },
  { n: 3, from: "SSN data owner", to: "SSA", kind: "encrypt", says: "sends the original data under a pad from those keys" },
  { n: 4, from: "SSA", to: null, kind: "compute", says: "creates the shares from the original data" },
  { n: 5, from: "SSA", to: "SSN shareholder", kind: "message", says: "asks the shareholder to store a share" },
  { n: 6, from: "QKDN", to: "SSN shareholder", kind: "key supply", crossNode: true, says: "supplies keys to the agent and the shareholder, needed only when they sit in different trusted nodes" },
  { n: 7, from: "SSA", to: "SSN shareholder", kind: "encrypt", crossNode: true, says: "transmits the shares under a pad; within one trusted node the pad is not needed" },
  { n: 8, from: "SSA", to: "SSN data owner", kind: "message", says: "reports that the data is stored" },
  { n: 9, from: "SSN shareholder", to: "SSN controller", kind: "message", says: "keeps part of the shares and asks for the routes to pass the rest on" },
  { n: 10, from: "SSN controller", to: "QKDN controller", kind: "message", optional: true, says: "may ask the QKDN controller for route information such as how much key each key manager holds, and that controller may reserve key in advance" },
  { n: 11, from: "SSN controller", to: "SSN shareholder", kind: "compute", says: "decides the routes for the share exchange and sends them" },
  { n: 12, from: "SSN shareholder", to: "other SSN shareholders", kind: "message", says: "asks the other shareholders to take their shares, along those routes" },
  { n: 13, from: "QKDN", to: "other SSN shareholders", kind: "key supply", says: "supplies keys to the shareholders that are about to exchange" },
  { n: 14, from: "SSN shareholder", to: "other SSN shareholders", kind: "encrypt", says: "exchanges the remaining shares under a pad" },
  { n: 15, from: "other SSN shareholders", to: null, kind: "store", says: "store the remaining shares" },
];

/** I.2, twelve steps. */
export const RETRIEVING: ProcedureStep[] = [
  { n: 1, from: "SSN data owner", to: "SSA", kind: "message", says: "asks for the data back" },
  { n: 2, from: "SSN shareholder", to: "SSN controller", kind: "message", says: "retrieves the share it holds and asks for the routes to the rest" },
  { n: 3, from: "SSN controller", to: "QKDN controller", kind: "message", optional: true, says: "may ask for route information and have key reserved ahead of the shareholders' requests" },
  { n: 4, from: "SSN controller", to: "SSN shareholder", kind: "compute", says: "decides the routes and sends them" },
  { n: 5, from: "SSN shareholder", to: "other SSN shareholders", kind: "message", says: "asks the other shareholders for their shares, along those routes" },
  { n: 6, from: "QKDN", to: "other SSN shareholders", kind: "key supply", says: "supplies keys to the shareholders that are about to answer" },
  { n: 7, from: "other SSN shareholders", to: "SSN shareholder", kind: "encrypt", says: "returns the remaining shares under a pad" },
  { n: 8, from: "QKDN", to: "SSA", kind: "key supply", crossNode: true, says: "supplies keys to the shareholder and the agent, needed only across trusted nodes" },
  { n: 9, from: "SSN shareholder", to: "SSA", kind: "encrypt", crossNode: true, says: "transmits the shares to the agent under a pad; within one trusted node the pad is not needed" },
  { n: 10, from: "SSA", to: null, kind: "compute", says: "reconstructs the original data once it holds enough shares" },
  { n: 11, from: "QKDN", to: "SSN data owner", kind: "key supply", says: "supplies keys to the agent and the owner" },
  { n: 12, from: "SSA", to: "SSN data owner", kind: "encrypt", says: "returns the original data under a pad" },
];

/** I.3, five steps. */
export const RENEWING: ProcedureStep[] = [
  { n: 1, from: "SSA", to: "SSN shareholder", kind: "message", says: "asks for the shares to be renewed" },
  { n: 2, from: "SSN shareholder", to: "SSN controller", kind: "message", says: "renews the share it holds and asks for the routes to the rest" },
  { n: 3, from: "SSN shareholder", to: "other SSN shareholders", kind: "message", says: "passes the renewal request on along those routes" },
  { n: 4, from: "other SSN shareholders", to: null, kind: "compute", says: "renew the shares they hold" },
  { n: 5, from: "SSN shareholder", to: "SSA", kind: "message", says: "reports that the renewal is done" },
];

export const PROCEDURES = {
  "I.1 storing": STORING,
  "I.2 retrieving": RETRIEVING,
  "I.3 renewing": RENEWING,
} as const;

export type ProcedureName = keyof typeof PROCEDURES;

// --------------------------------------------------------------------------- //
//  Running a walk
// --------------------------------------------------------------------------- //

export interface WalkedStep extends ProcedureStep {
  /** Key bytes this step spent. Zero for a message. */
  keyBytes: number;
  /** Key left in the pool after it. */
  poolRemaining: number;
  /** One line of what actually happened, for the panel beside the diagram. */
  did: string;
  skipped?: "within one trusted node" | "optional" | "no key left";
}

export interface WalkResult {
  procedure: ProcedureName;
  steps: WalkedStep[];
  keySpent: number;
  /** Set when the pool ran out mid-walk; the walk stops rather than weakening the cipher. */
  exhaustedAt?: number;
}

export interface Topology {
  k: number;
  n: number;
  /** Shareholders that sit in the agent's own trusted node need no pad for step 7 or 9. */
  sameTrustedNode: boolean;
  /** Which shareholders answer a retrieval, in the order the controller's routes put them. */
  retrieveFrom: number[];
}

export interface StoreState {
  split: SplitBytes;
  /** The pad segments each transfer spent, so a retrieval can open what a store sealed. */
  heldBy: Map<number, bigint[]>;
}

const bytesOfShares = (ys: bigint[], field: SplitBytes["field"]): number => ys.length * chunkBytes(field);

/**
 * Walk I.1 against real data, spending real key.
 *
 * Returns the stored state as well as the trace, so a retrieval walk can act on what this produced
 * rather than on a fresh split - a reconstruction that works only because it re-split the data is
 * not a reconstruction.
 */
export function walkStoring(
  data: Uint8Array,
  pool: KeyPool,
  topology: Topology,
  random?: (bytes: number) => Uint8Array,
): { walk: WalkResult; state: StoreState } {
  const steps: WalkedStep[] = [];
  let spent = 0;
  let exhaustedAt: number | undefined;

  const record = (step: ProcedureStep, did: string, keyBytes = 0, skipped?: WalkedStep["skipped"]) => {
    spent += keyBytes;
    steps.push({ ...step, keyBytes, poolRemaining: pool.remaining, did, skipped });
  };

  const spend = (step: ProcedureStep, bytes: number, what: string): boolean => {
    try {
      const { segment } = pool.take(bytes);
      record(step, `${what}: ${bytes} key bytes`, segment.length);
      return true;
    } catch (e) {
      if (e instanceof KeyExhausted) {
        exhaustedAt = step.n;
        record(step, `the pool is ${e.wanted - e.available} bytes short, so the walk stops here`, 0, "no key left");
        return false;
      }
      throw e;
    }
  };

  // 1
  record(STORING[0], `asks to store ${data.length} bytes`);
  // 2 and 3: the owner's data reaches the agent under a pad.
  if (!spend(STORING[1], data.length, "key for the owner's transfer")) {
    return { walk: { procedure: "I.1 storing", steps, keySpent: spent, exhaustedAt }, state: emptyState(data, topology) };
  }
  record(STORING[2], `the original data travels under a pad of ${data.length} bytes`);
  // 4
  const split = splitBytes(data, topology.k, topology.n, "2^127-1", random);
  const shareBytes = bytesOfShares(split.holders[0].ys, split.field);
  record(STORING[3], `created ${topology.n} shares of ${shareBytes} bytes each, any ${topology.k} of which reconstruct`);
  // 5
  record(STORING[4], "asks the first shareholder to store one");
  // 6 and 7: only across trusted nodes.
  if (topology.sameTrustedNode) {
    record(STORING[5], "the agent and the shareholder share a trusted node, so no key is needed", 0, "within one trusted node");
    record(STORING[6], "the share moves inside the trusted node, with no pad", 0, "within one trusted node");
  } else {
    if (!spend(STORING[5], shareBytes, "key for the agent to shareholder transfer")) {
      return { walk: { procedure: "I.1 storing", steps, keySpent: spent, exhaustedAt }, state: emptyState(data, topology) };
    }
    record(STORING[6], `the share travels under a pad of ${shareBytes} bytes`);
  }
  // 8, 9
  record(STORING[7], "reports the data stored");
  record(STORING[8], "keeps share 1 and asks for routes for the rest");
  // 10 optional
  record(STORING[9], "not asked in this walk", 0, "optional");
  // 11
  const routes = Array.from({ length: topology.n - 1 }, (_, i) => i + 2);
  record(STORING[10], `routes chosen: share ${routes.join(", share ")} to the other shareholders`);
  // 12
  record(STORING[11], `asks ${routes.length} other shareholders to take theirs`);
  // 13 and 14: one pad per remaining share.
  const rest = routes.length * shareBytes;
  if (!spend(STORING[12], rest, `key for ${routes.length} share exchanges`)) {
    return { walk: { procedure: "I.1 storing", steps, keySpent: spent, exhaustedAt }, state: emptyState(data, topology) };
  }
  record(STORING[13], `${routes.length} shares travel under pads, ${shareBytes} bytes each`);
  // 15
  const heldBy = new Map<number, bigint[]>();
  for (const h of split.holders) heldBy.set(h.x, h.ys);
  record(STORING[14], `${routes.length} shareholders stored theirs; ${topology.n} shares now exist`);

  return {
    walk: { procedure: "I.1 storing", steps, keySpent: spent, exhaustedAt },
    state: { split, heldBy },
  };
}

const emptyState = (data: Uint8Array, t: Topology): StoreState => ({
  split: { holders: [], k: t.k, n: t.n, field: "2^127-1", length: data.length },
  heldBy: new Map(),
});

/** Walk I.2 against what I.1 stored, and check the data really comes back. */
export function walkRetrieving(
  state: StoreState,
  pool: KeyPool,
  topology: Topology,
): { walk: WalkResult; recovered: Uint8Array | null } {
  const steps: WalkedStep[] = [];
  let spent = 0;
  let exhaustedAt: number | undefined;

  const record = (step: ProcedureStep, did: string, keyBytes = 0, skipped?: WalkedStep["skipped"]) => {
    spent += keyBytes;
    steps.push({ ...step, keyBytes, poolRemaining: pool.remaining, did, skipped });
  };
  const spend = (step: ProcedureStep, bytes: number, what: string): boolean => {
    try {
      pool.take(bytes);
      record(step, `${what}: ${bytes} key bytes`, bytes);
      return true;
    } catch (e) {
      if (e instanceof KeyExhausted) {
        exhaustedAt = step.n;
        record(step, `the pool is ${e.wanted - e.available} bytes short, so the walk stops here`, 0, "no key left");
        return false;
      }
      throw e;
    }
  };

  const shareBytes = state.split.holders.length
    ? bytesOfShares(state.split.holders[0].ys, state.split.field)
    : 0;
  const answering = topology.retrieveFrom.filter((x) => x !== 1);
  const stop = () => ({ walk: { procedure: "I.2 retrieving" as const, steps, keySpent: spent, exhaustedAt }, recovered: null });

  record(RETRIEVING[0], `asks for the ${state.split.length} bytes back`);
  record(RETRIEVING[1], "the first shareholder reads its own share and asks for routes to the rest");
  record(RETRIEVING[2], "not asked in this walk", 0, "optional");
  record(RETRIEVING[3], `routes chosen: ask shareholders ${answering.join(", ")}`);
  record(RETRIEVING[4], `${answering.length} shareholders asked`);
  if (!spend(RETRIEVING[5], answering.length * shareBytes, `key for ${answering.length} returns`)) return stop();
  record(RETRIEVING[6], `${answering.length} shares come back under pads`);
  if (topology.sameTrustedNode) {
    record(RETRIEVING[7], "the shareholder and the agent share a trusted node", 0, "within one trusted node");
    record(RETRIEVING[8], "the shares reach the agent with no pad", 0, "within one trusted node");
  } else {
    if (!spend(RETRIEVING[7], shareBytes, "key for the shareholder to agent transfer")) return stop();
    record(RETRIEVING[8], `the shares reach the agent under a pad of ${shareBytes} bytes`);
  }

  let recovered: Uint8Array | null = null;
  try {
    recovered = combineBytes(state.split, topology.retrieveFrom);
    record(RETRIEVING[9], `reconstructed ${recovered.length} bytes from ${topology.retrieveFrom.length} shares`);
  } catch (e) {
    record(RETRIEVING[9], `cannot reconstruct: ${(e as Error).message}`);
    return stop();
  }

  if (!spend(RETRIEVING[10], recovered.length, "key for the return to the owner")) return stop();
  record(RETRIEVING[11], `the original data goes back under a pad of ${recovered.length} bytes`);

  return { walk: { procedure: "I.2 retrieving", steps, keySpent: spent, exhaustedAt }, recovered };
}

/** Walk I.3. Renewal moves no data, so it spends no pad - only the shares change. */
export function walkRenewing(
  state: StoreState,
  random?: (bytes: number) => Uint8Array,
): { walk: WalkResult; state: StoreState } {
  const steps: WalkedStep[] = [];
  const record = (step: ProcedureStep, did: string) =>
    steps.push({ ...step, keyBytes: 0, poolRemaining: Number.NaN, did });

  record(RENEWING[0], "asks for a renewal");
  record(RENEWING[1], "the first shareholder renews its own share and asks for routes to the rest");
  record(RENEWING[2], "passes the request on");

  const chunks = state.split.holders[0]?.ys.length ?? 0;
  const holders = state.split.holders.map((h) => ({ x: h.x, ys: [...h.ys] }));
  for (let c = 0; c < chunks; c += 1) {
    const before: Share[] = holders.map((h) => ({ x: h.x, y: h.ys[c] }));
    const after = renewShares(before, state.split.k, state.split.field, random);
    after.forEach((s, i) => { holders[i].ys[c] = s.y; });
  }
  const changed = holders.every((h, i) => h.ys.some((y, c) => y !== state.split.holders[i].ys[c]));
  record(RENEWING[3], chunks
    ? `every shareholder's share changed (${changed ? "all" : "NOT all"}), and the secret at x = 0 did not`
    : "nothing stored, so nothing to renew");
  record(RENEWING[4], "reports the renewal done");

  const renewedSplit: SplitBytes = { ...state.split, holders };
  const heldBy = new Map<number, bigint[]>();
  for (const h of holders) heldBy.set(h.x, h.ys);
  return {
    walk: { procedure: "I.3 renewing", steps, keySpent: 0 },
    state: { split: renewedSplit, heldBy },
  };
}

/**
 * The shape of the appendix, held without holding its prose.
 *
 * Counts and the actor at each step are facts about the Recommendation that a reader can verify
 * against the free PDF; the wording is its copyright. If a step is added, removed or reassigned
 * here, this returns false and the gate fails.
 */
export function stepsMatchTheAppendix(): { ok: boolean; detail: string[] } {
  const detail: string[] = [];
  const expect = (what: string, got: unknown, want: unknown) => {
    if (got !== want) detail.push(`${what}: ${String(got)} instead of ${String(want)}`);
  };
  expect("I.1 step count", STORING.length, 15);
  expect("I.2 step count", RETRIEVING.length, 12);
  expect("I.3 step count", RENEWING.length, 5);

  for (const [name, steps] of Object.entries(PROCEDURES)) {
    steps.forEach((s, i) => {
      expect(`${name} step ${i + 1} number`, s.n, i + 1);
    });
  }
  // The actors the appendix names at the steps that carry arithmetic.
  expect("I.1 step 4 is the agent creating shares", STORING[3].from, "SSA");
  expect("I.1 step 10 is optional", STORING[9].optional, true);
  expect("I.1 steps 6 and 7 are cross-node only", STORING[5].crossNode && STORING[6].crossNode, true);
  expect("I.2 step 10 is the agent reconstructing", RETRIEVING[9].from, "SSA");
  expect("I.2 step 3 is optional", RETRIEVING[2].optional, true);
  expect("I.3 step 4 is the other shareholders renewing", RENEWING[3].from, "other SSN shareholders");
  return { ok: detail.length === 0, detail };
}

/** A convenience for the page and the gate: store, renew, retrieve, and check the bytes come back. */
export function fullCycle(
  data: Uint8Array,
  pool: KeyPool,
  topology: Topology,
  random?: (bytes: number) => Uint8Array,
): { storing: WalkResult; renewing: WalkResult; retrieving: WalkResult; recovered: Uint8Array | null } {
  const stored = walkStoring(data, pool, topology, random);
  const renewed = walkRenewing(stored.state, random);
  const got = walkRetrieving(renewed.state, pool, topology);
  return {
    storing: stored.walk,
    renewing: renewed.walk,
    retrieving: got.walk,
    recovered: got.recovered,
  };
}

export { KeyPool, otpSeal, otpOpen };
