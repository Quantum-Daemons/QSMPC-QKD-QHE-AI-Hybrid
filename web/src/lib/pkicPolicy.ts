// The CBOM read under a policy in the PKI Consortium's CBOM policy format (Round 86, SB12; the owner's choice of
// 2026-12-03), and this page's NIST IR 8547 reading written out in that format.
//
// The PKI Consortium's CBOM working group publishes, under the MIT License, a policy format (pkic.cbom.policy 0.2), a
// classification-set format (pkic.cbom.classification 0.1), a result format (pkic.cbom.policy-result 0.1) and an
// evaluator, docs/methodology/evaluate_policy.py (https://github.com/pkic/cbom, commit 1f6288c, read 2026-12-03). Its
// example policy applies NIST IR 8547 (final) to the algorithms a CBOM discloses: "an example policy, not advice",
// marked illustrative and mechanical. The functions below apply a policy the way that evaluator's algorithm-transition
// method does: a name is classified by the set after removing everything but letters and digits and folding case, the
// first schedule rule whose conditions hold is the matched rule, and a date after a rule's "deprecatedAfter" or
// "disallowedAfter" moves the status. A name the set does not carry stays unclassified. The policy and its set are
// read only if the set's SHA-256 is the one the policy pins, as the evaluator requires.
//
// The working group's evaluator reads the interfaces of a CBOM written to its own disclosure profile (CycloneDX 2.0).
// This repository's CBOM (CycloneDX 1.7) lists algorithms, so each finding here is one algorithm asset, by its
// bom-ref and its name; the classification, the schedule and the dates are the evaluator's. What the page shows is the
// matched rule, the policy's own word for the status on the date, its source, the policy's version and digest, and
// the date the files were read: no verdict of this page's, no advice. tests/test_r86_pkic_policy.py holds these
// functions to a result the working group's evaluator wrote, finding by finding, and the result and the written
// policy to the group's schemas.
import { IR8547, RULES, type Ir8547Rule } from "./ir8547";
import type { CbomDoc } from "./cbomReport";

/** Where the vendored policy and its classification set come from (web/public/cbom/pkic/PROVENANCE.txt). */
export const PKIC = {
  repo: "https://github.com/pkic/cbom",
  commit: "1f6288cab76a21000f83dbb3341279428bafed69",
  read: "2026-12-03",
  licence: "MIT",
  policyFile: "policy-algorithm-transition.policy.json",
  policyVersion: "0.4",
  policySha256: "e1b99cee28cc0494ce5f2c220cc4238021867bad52d9669d0d479d66bba1b08d",
  classificationFile: "pkic-example-algorithms.classification.json",
  classificationVersion: "0.1",
  classificationSha256: "463c109c0cc29f3ea48e286cf80ff83fceb6821a000158043be3c40c8e04a57d",
} as const;

export type PkicStatus = "acceptable" | "deprecated" | "disallowed";

export interface PkicClassificationEntry {
  names: string[];
  family?: string;
  securityStrength?: number;
  quantumVulnerable: boolean;
  note?: string;
}

export interface PkicWhen {
  quantumVulnerable?: boolean;
  securityStrength?: number;
  securityStrengthBelow?: number;
  securityStrengthAtLeast?: number;
}

export interface PkicScheduleRule {
  when: PkicWhen;
  status?: PkicStatus;
  deprecatedAfter?: string;
  disallowedAfter?: string;
  note?: string;
}

export interface PkicDigest { alg: string; value: string }

export interface PkicPolicy {
  policyFormat: string;
  policyFormatVersion: string;
  policyId: string;
  version: string;
  title?: string;
  status?: string;
  interpretation?: string;
  source?: { title?: string; url?: string; published?: string; status?: string };
  method: string;
  classification?: PkicClassificationEntry[];
  classificationSource?: { setId: string; version: string; file: string; digest: PkicDigest };
  schedule?: PkicScheduleRule[];
  [key: string]: unknown;
}

export interface PkicClassificationSet {
  classificationFormat: string;
  classificationFormatVersion: string;
  setId: string;
  version: string;
  status: string;
  entries: PkicClassificationEntry[];
  [key: string]: unknown;
}

/** A policy ready to apply: the policy, its SHA-256, and the entries it classifies by (its set's, then its own). */
export interface LoadedPolicy {
  policy: PkicPolicy;
  file: string;
  sha256: string;
  entries: PkicClassificationEntry[];
  classificationSource: { setId: string; version: string; file: string; digest: PkicDigest } | null;
}

export interface PkicFinding {
  document: string;
  asset: string;
  value: string;
  family?: string | null;
  securityStrength?: number | null;
  quantumVulnerable?: boolean;
  status: string;
  /** The matched rule's place in the policy's schedule, counted from 1; absent when no rule matched or the name is unclassified. */
  scheduleRule?: number;
  nextTransition?: { status: string; after: string };
}

export interface PkicResult {
  resultFormat: "pkic.cbom.policy-result";
  resultFormatVersion: "0.1";
  policy: { policyId: string; version: string; file: string; digest: PkicDigest; classificationSource?: { setId: string; version: string; file: string; digest: PkicDigest } };
  evaluationDate: string;
  documents: { file: string; serialNumber: string; version: number; digest: PkicDigest }[];
  summary: Record<string, number>;
  findings: PkicFinding[];
  notAsserted: string[];
}

/** The evaluator's literal values (LITERALS in evaluate_policy.py). */
export const LITERALS: Record<string, string> = {
  none: "not-applicable", "deployment-defined": "not-fixed-by-product", "peer-defined": "decided-by-peer",
};

/** What a result does not assert, as the evaluator writes it (NOT_ASSERTED in evaluate_policy.py). */
export const NOT_ASSERTED: readonly string[] = [
  "that the disclosed values are true; the policy was applied to what the CBOMs state",
  "anything about interfaces or algorithms the CBOMs do not disclose",
  "that the policy is right; it is an example, and its source should be checked",
  "anything after the evaluation date; the same facts give a different result under a later date or policy version",
];

/** The evaluator's name key: lower case, letters and digits only. */
export function norm(name: string): string {
  return String(name).toLowerCase().replace(/[^a-z0-9]/g, "");
}

/** A lookup by name over the entries, a later entry winning for a name two carry, as in the evaluator. */
export function classifier(entries: readonly PkicClassificationEntry[]): (name: string) => PkicClassificationEntry | undefined {
  const table = new Map<string, PkicClassificationEntry>();
  for (const e of entries) for (const n of e.names ?? []) table.set(norm(n), e);
  return (name) => table.get(norm(name));
}

/** The first schedule rule whose conditions hold for the entry, and its place counted from 1 (schedule_for). */
export function scheduleFor(policy: PkicPolicy, cls: PkicClassificationEntry): { rule: PkicScheduleRule; index: number } | null {
  const rules = policy.schedule ?? [];
  for (let i = 0; i < rules.length; i += 1) {
    const w = rules[i].when ?? {};
    if ("quantumVulnerable" in w && w.quantumVulnerable !== cls.quantumVulnerable) continue;
    const s = cls.securityStrength;
    if ("securityStrength" in w && s !== w.securityStrength) continue;
    if ("securityStrengthBelow" in w && !(s !== undefined && s !== null && s < (w.securityStrengthBelow as number))) continue;
    if ("securityStrengthAtLeast" in w && !(s !== undefined && s !== null && s >= (w.securityStrengthAtLeast as number))) continue;
    return { rule: rules[i], index: i + 1 };
  }
  return null;
}

/** The status a rule gives on an ISO date, and the next transition it holds (status_on): "after 2030-12-31" moves on 2031-01-01. */
export function statusOn(rule: PkicScheduleRule | null, isoDate: string): { status: string; next: { status: string; after: string } | null } {
  if (rule?.status) return { status: rule.status, next: null };
  let status = "acceptable";
  let next: { status: string; after: string } | null = null;
  for (const [key, label] of [["deprecatedAfter", "deprecated"], ["disallowedAfter", "disallowed"]] as const) {
    const after = rule?.[key];
    if (!after) continue;
    if (isoDate > after) status = label;
    else if (next === null) next = { status: label, after };
  }
  return { status, next };
}

/** One value read under a loaded policy on a date, as the evaluator's algorithm-transition method reads it. */
export function readValue(loaded: LoadedPolicy, value: string, isoDate: string): Omit<PkicFinding, "document" | "asset" | "value"> {
  if (value in LITERALS) return { status: LITERALS[value] };
  const cls = classifier(loaded.entries)(value);
  if (!cls) return { status: "unclassified" };
  const matched = scheduleFor(loaded.policy, cls);
  const { status, next } = statusOn(matched?.rule ?? null, isoDate);
  const out: Omit<PkicFinding, "document" | "asset" | "value"> = {
    // As the evaluator writes them: an entry without a family or a strength gives null, not an absent key.
    family: cls.family ?? null, securityStrength: cls.securityStrength ?? null, quantumVulnerable: cls.quantumVulnerable, status,
  };
  if (matched) out.scheduleRule = matched.index;
  if (next) out.nextTransition = next;
  return out;
}

/** Throws unless the object is a policy this page can apply: the format, and the algorithm-transition method. */
export function checkPolicy(policy: unknown): PkicPolicy {
  const p = policy as PkicPolicy;
  if (!p || typeof p !== "object" || p.policyFormat !== "pkic.cbom.policy") throw new Error("not a pkic.cbom.policy document");
  for (const k of ["policyFormatVersion", "policyId", "version", "method"] as const) {
    if (typeof p[k] !== "string") throw new Error(`the policy has no ${k}`);
  }
  if (p.method !== "algorithm-transition") throw new Error(`this page applies the algorithm-transition method only, not ${p.method}`);
  if (!Array.isArray(p.schedule)) throw new Error("the policy has no schedule");
  return p;
}

/**
 * The policy with the entries it classifies by. A policy that names a classification set under classificationSource
 * needs the set, with the SHA-256 the policy pins and the same set id and version (load_classification): a changed set
 * cannot change a result unseen. The set's entries come first and the policy's own after, so the policy's own entry
 * wins for a name both carry.
 */
export function loadPolicy(policy: unknown, file: string, sha256: string,
                           set?: { doc: unknown; sha256: string } | null): LoadedPolicy {
  const p = checkPolicy(policy);
  let entries: PkicClassificationEntry[] = [];
  let source: LoadedPolicy["classificationSource"] = null;
  const ref = p.classificationSource;
  if (ref) {
    if (!set) throw new Error(`the policy classifies by ${ref.file}, which was not given`);
    if (set.sha256 !== ref.digest?.value) throw new Error(`${ref.file} does not match the digest the policy pins`);
    const doc = set.doc as PkicClassificationSet;
    if (!doc || doc.classificationFormat !== "pkic.cbom.classification") throw new Error(`${ref.file} is not a pkic.cbom.classification document`);
    if (doc.setId !== ref.setId || doc.version !== ref.version) {
      throw new Error(`${ref.file} is ${doc.setId} ${doc.version}, but the policy names ${ref.setId} ${ref.version}`);
    }
    entries = [...(doc.entries ?? [])];
    source = { setId: ref.setId, version: ref.version, file: ref.file, digest: { alg: "SHA-256", value: set.sha256 } };
  }
  entries = [...entries, ...(p.classification ?? [])];
  return { policy: p, file, sha256, entries, classificationSource: source };
}

/** Every algorithm the CBOM lists, read under the policy on the date. */
export function findingsFor(loaded: LoadedPolicy, doc: CbomDoc, file: string, isoDate: string): PkicFinding[] {
  return doc.components.map((c) => ({ document: file, asset: c["bom-ref"], value: c.name, ...readValue(loaded, c.name, isoDate) }));
}

/** The result in the working group's format: the policy and the CBOM by digest, the date, the findings, what it does not assert. */
export function policyResult(loaded: LoadedPolicy, doc: CbomDoc, file: string, cbomSha256: string, isoDate: string): PkicResult {
  const findings = findingsFor(loaded, doc, file, isoDate);
  const summary: Record<string, number> = {};
  for (const f of findings) summary[f.status] = (summary[f.status] ?? 0) + 1;
  return {
    resultFormat: "pkic.cbom.policy-result",
    resultFormatVersion: "0.1",
    policy: {
      policyId: loaded.policy.policyId, version: loaded.policy.version, file: loaded.file,
      digest: { alg: "SHA-256", value: loaded.sha256 },
      ...(loaded.classificationSource ? { classificationSource: loaded.classificationSource } : {}),
    },
    evaluationDate: isoDate,
    documents: [{ file, serialNumber: doc.serialNumber, version: doc.version, digest: { alg: "SHA-256", value: cbomSha256 } }],
    summary,
    findings,
    notAsserted: [...NOT_ASSERTED],
  };
}

/** The matched rule in words: its place, its conditions, and what it gives. */
export function describeRule(policy: PkicPolicy, index: number | undefined): string {
  if (!index) return "no rule";
  const r = (policy.schedule ?? [])[index - 1];
  if (!r) return "no rule";
  const w = r.when ?? {};
  const cond: string[] = [];
  if ("quantumVulnerable" in w) cond.push(w.quantumVulnerable ? "quantum-vulnerable" : "not quantum-vulnerable");
  if ("securityStrength" in w) cond.push(`strength ${w.securityStrength}`);
  if ("securityStrengthBelow" in w) cond.push(`strength below ${w.securityStrengthBelow}`);
  if ("securityStrengthAtLeast" in w) cond.push(`strength at least ${w.securityStrengthAtLeast}`);
  const gives = r.status ? r.status
    : [r.deprecatedAfter ? `deprecated after ${r.deprecatedAfter}` : "", r.disallowedAfter ? `disallowed after ${r.disallowedAfter}` : ""].filter(Boolean).join(", ");
  return `rule ${index} of ${(policy.schedule ?? []).length}: ${cond.join(", ") || "any"}; ${gives || "acceptable"}`;
}

/** What the page shows of the policy: its id, version, digest, its set's digest, its source and the date read. Nothing else. */
export function policyHeader(loaded: LoadedPolicy, read: string): {
  policyId: string; version: string; digest: string; classification: string | null; source: string; read: string;
} {
  const s = loaded.policy.source;
  return {
    policyId: loaded.policy.policyId,
    version: loaded.policy.version,
    digest: loaded.sha256,
    classification: loaded.classificationSource ? `${loaded.classificationSource.setId} ${loaded.classificationSource.version}, SHA-256 ${loaded.classificationSource.digest.value}` : null,
    source: s ? [s.title, s.published ? `(${s.status ?? "published"} ${s.published})` : "", s.url].filter(Boolean).join(" ") : "the policy names no source",
    read,
  };
}

/** What the page shows of each asset: the name, the matched rule, the policy's word for the status, the next transition. Nothing else. */
export function displayRows(loaded: LoadedPolicy, findings: readonly PkicFinding[]): { asset: string; value: string; rule: string; status: string; next: string }[] {
  return findings.map((f) => ({
    asset: f.asset,
    value: f.value,
    rule: f.status === "unclassified" ? "no entry in the classification for this name" : describeRule(loaded.policy, f.scheduleRule),
    status: f.status,
    next: f.nextTransition ? `${f.nextTransition.status} after ${f.nextTransition.after}` : "",
  }));
}

// ---- This page's IR 8547 reading, written in the working group's format -------------------------------------------

/** The families of the assets IR 8547's tables name, and ML-DSA-44, which Table 3 lists and the CBOM does not use. */
const FAMILY: Record<string, string> = {
  "crypto/ml-kem-768": "ML-KEM", "crypto/ml-kem-1024": "ML-KEM", "crypto/x25519": "EC", "crypto/ecdh-p256": "EC",
  "crypto/aes-256-gcm": "AES", "crypto/ml-dsa-65": "ML-DSA", "crypto/ml-dsa-87": "ML-DSA",
  "crypto/sha-256": "SHA-2", "crypto/sha-384": "SHA-2", "crypto/sha-512": "SHA-2", "crypto/shake256": "SHA-3",
};

/** IR 8547 Table 3's third ML-DSA parameter set (128 bits of classical security, category 2), which the CBOM does not use. */
export const ML_DSA_44: PkicClassificationEntry = {
  names: ["ML-DSA-44"], family: "ML-DSA", securityStrength: 128, quantumVulnerable: false,
  note: "NIST IR 8547 Table 3 (final): 128 bits of classical security, security category 2. Not used by this repository's code; listed so the ML-DSA row is whole.",
};

function entryFor(r: Ir8547Rule, name: string): PkicClassificationEntry {
  const e: PkicClassificationEntry = { names: [name], quantumVulnerable: r.quantumVulnerable };
  if (FAMILY[r.ref]) e.family = FAMILY[r.ref];
  if (r.classicalBits !== null) e.securityStrength = r.classicalBits;
  e.note = `NIST IR 8547, ${r.basis}.`;
  return e;
}

/**
 * This page's reading of NIST IR 8547 as a pkic.cbom.policy 0.2 document with its classification inline: an entry for
 * each asset whose row rests on one of IR 8547's tables (the CBOM's name, the table's classical strength where it
 * states one, and whether a large quantum computer breaks it), ML-DSA-44 from Table 3, and the schedule section 4.1.2
 * and Table 4 give: quantum-vulnerable cryptography deprecated after 2030 and disallowed after 2035. Assets outside the
 * tables are left out, so this policy reads them as unclassified. Illustrative and mechanical, like the group's example.
 */
export function ir8547AsPkicPolicy(names: Record<string, string>): PkicPolicy {
  const classification = RULES.filter((r) => r.basis.startsWith("Table") || r.ref === "crypto/x25519")
    .map((r) => entryFor(r, names[r.ref] ?? r.ref.replace(/^crypto\//, "")));
  classification.push(ML_DSA_44);
  return {
    policyFormat: "pkic.cbom.policy",
    policyFormatVersion: "0.2",
    policyId: "qsh.ir8547.algorithm-transition",
    version: IR8547.read,
    title: "NIST IR 8547 (final) as this repository's CBOM panel reads it",
    status: "illustrative",
    interpretation: "mechanical",
    $comment: "Written by the QSH demo's CBOM panel. Not advice and not a certification: the entries are the classical strengths IR 8547's tables state for the algorithms this repository's CBOM names, and the schedule is the dates section 4.1.2 and Table 4 give all quantum-vulnerable cryptography. Check them against the NIST publication before relying on them.",
    source: { title: IR8547.title, url: IR8547.url, published: "2026-10-27", status: "final" },
    method: "algorithm-transition",
    inputs: { components: "the CBOM's algorithm components, each read by its name" },
    classification,
    schedule: [
      { when: { quantumVulnerable: true }, deprecatedAfter: "2030-12-31", disallowedAfter: "2035-12-31",
        note: "IR 8547 section 4.1.2: NIST will deprecate quantum-vulnerable cryptography after 2030 and disallow it after 2035; Table 4 gives the same dates for elliptic-curve DH." },
      { when: { quantumVulnerable: false }, status: "acceptable", note: "No transition date in IR 8547." },
    ],
  };
}
