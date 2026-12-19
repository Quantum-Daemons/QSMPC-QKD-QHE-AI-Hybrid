/**
 * The use-case canvas draws each stage where the code runs it, the way its data goes.
 *
 * WHY THIS EXISTS (Round 80)
 *
 * The canvas replaced a sequence diagram that drew the satellite's key and telemetry going UP, ground
 * to satellite, on a link the code models as a downlink (Liao et al. 2017's Micius), and that drew
 * two cohorts for a secure sum the run makes over four. A drawing states facts about the code, and
 * nothing checked them. `canvasRow` (src/lib/useCaseFlows.ts) is where the canvas reads them from,
 * and this asserts them there:
 *   1. every stage of every use case has a home on the canvas: components, a lane, or a full-width
 *      row; none falls through to the generic default;
 *   2. the satellite's quantum key and its QSDC telemetry come down the link, satellite to ground,
 *      and the fibre key goes from source to detectors;
 *   3. a many-party stage draws the parties the run has: the configured count before a run, and the
 *      run's own count once it reports one;
 *   4. the private inference's client is the side whose input it protects: Bank B's transaction on
 *      finance, the hospital's and the cohort's data on medical and genomics, the carrier's row on telecom;
 *   5. a PQC-only profile draws no quantum lane: the key stages are dropped, and the satellite's
 *      telemetry, which the browser then sends under the session key with QSDC skipped, is drawn
 *      as the classical exchange it is. Both figures drew a quantum QSDC arrow there until Round 80;
 *   6. the legend lists the lanes the canvas draws and no others, and the key bus exactly where a
 *      stage reads the session key (the PSI, which seals its OPRF messages under keys derived from it;
 *      since Round 84 the federated masks take their seeds from a key agreement per pair, X25519 and, since
 *      Round 86 batch 46, ML-KEM-768). Until Round 81 it listed all five
 *      everywhere, so telecom and satellite explained CKKS, MPC and key lanes neither draws. Since Round 86
 *      (batch 4) telecom's IDS stage draws its CKKS and garbled-circuit halves, which round86-batch3 put in it,
 *      and its caption says the argmax runs on shares; satellite still draws neither;
 *   7. the caption says what the run does: the MPC-FHE sentence only where a private inference
 *      runs, no WAN between a satellite and its ground station, and no simulated quantum channel
 *      under a profile that has none. One caption served all five until Round 81;
 *   8. every use case the E2E page's selector offers has a canvas, the generic demo included;
 *   9. a step that ran and did not succeed BY DESIGN says what happened (Round 85): the satellite's
 *      QSDC withheld by its link budget badged "withheld", a QKD step with a zero finite key "no key",
 *      never the "failed" a real error keeps. In a pairwise walk the satellite page badged QSDC
 *      "failed" in 33 of 38 combinations, every one of them the model working as intended.
 *  10. the lending canvas's modelled FHEVM view (Round 86, src/lib/fhevmModel.ts) places every step, draws
 *      only ciphertext and threshold-decryption lanes and no key bus, labels each with its own legend,
 *      uses no stage id a run reports, says in its caption that nothing of Zama's runs, adds up its HCU
 *      from Zama's per-operation figures, and takes its counts from the run only when the run has them.
 *
 * HOW IT LOADS THE TS: esbuild bundles the module to a temp ESM file, as check_calibration.mjs does.
 *
 * Run: npm run check:use-case-canvas   (CHECK_MODULE=<path> checks another copy of the module)
 */
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const MODULE = process.env.CHECK_MODULE ?? join(WEB, "src/lib/useCaseFlows");
const failures = [];
const check = (name, ok, detail) => { if (!ok) failures.push(`${name}: ${detail}`); };

const dir = mkdtempSync(join(tmpdir(), "qsh-canvas-"));
const entry = join(dir, "entry.ts");
writeFileSync(entry, `export { USECASE_SPECS, canvasRow, visibleSteps, kindOf, drawnChannels, captionOf, consumesSessionKey, failWordOf } from ${JSON.stringify(MODULE)};\n`
  + `export { appConfig } from ${JSON.stringify(join(WEB, "src/lib/config"))};\n`
  + `export { USECASES } from ${JSON.stringify(join(WEB, "src/lib/useCases"))};\n`
  + `export { drawnChannelsOf } from ${JSON.stringify(MODULE)};\n`
  + `export { FHEVM_SPEC, FHEVM_CAPTION, FHEVM_LEGEND, FHEVM_READ, FHEVM_SOURCES, HCU, HCU_LIMIT, checkCost } from ${JSON.stringify(join(WEB, "src/lib/fhevmModel"))};\n`);
const out = join(dir, "bundle.mjs");
execFileSync("npx", ["esbuild", entry, "--bundle", "--format=esm", "--platform=node",
                     `--outfile=${out}`, "--log-level=error"], { cwd: WEB, stdio: "pipe" });
const m = await import(pathToFileURL(out).href);
rmSync(dir, { recursive: true, force: true });

const cfg = m.appConfig();
const rowsOf = (usecase, config = {}, metrics = {}) =>
  m.visibleSteps(usecase, config).map((s) => ({ s, row: m.canvasRow(usecase, s, m.kindOf(s, config), metrics, config) }));
const find = (rows, stageId, pred = () => true) => rows.find((r) => r.s.stageId === stageId && pred(r.row));

// 1. A home for every stage.
for (const usecase of Object.keys(m.USECASE_SPECS)) {
  for (const { s, row } of rowsOf(usecase)) {
    const placed = row.wide || row.many || (row.a && row.a !== "runs locally") || (row.b && row.b !== "runs locally");
    check("placed", placed, `${usecase}.${s.stageId} has no component, lane or full-width row on the canvas`);
    if (row.a && row.b) check("lane", !!row.flow && row.channel !== "none",
      `${usecase}.${s.stageId} has components on both sides and no lane between them`);
  }
}

// 2. Which way the quantum channel goes.
const sat = rowsOf("satellite_comms");
check("downlink", find(sat, "satellite_qkd")?.row.flow === "ba",
  `the satellite's QKD key is drawn ${find(sat, "satellite_qkd")?.row.flow}; the code models a downlink, satellite to ground ("ba")`);
check("downlink", find(sat, "qsdc_telemetry")?.row.flow === "ba",
  `the satellite's QSDC telemetry is drawn ${find(sat, "qsdc_telemetry")?.row.flow}; it comes down the link ("ba")`);
check("downlink", find(sat, "satellite_qkd")?.row.channel === "quantum", "the satellite's key lane is not a quantum channel");
for (const usecase of ["finance_aml", "medical_fl", "genomics", "telecom_ids"]) {
  const q = find(rowsOf(usecase), "qkd_key_agreement");
  check("fibre", q?.row.flow === "ab" && q?.row.channel === "quantum",
    `${usecase}'s fibre key is drawn ${q?.row.flow} on ${q?.row.channel}; source to detectors on the quantum channel`);
}

// 3. The run's parties.
const hospitals = Number(cfg.federated?.hospitals);
const fl = find(rowsOf("medical_fl"), "federated_training");
check("parties", fl?.row.many?.count === hospitals,
  `medical's federated stage draws ${fl?.row.many?.count} hospitals before a run; the config trains ${hospitals}`);
const fl6 = find(rowsOf("medical_fl", {}, { qfl_clients: 6 }), "federated_training");
check("parties", fl6?.row.many?.count === 6, `a run reporting 6 federated clients draws ${fl6?.row.many?.count}`);
const cohorts = Number(cfg.data?.genomics_biobanks);
const sum = find(rowsOf("genomics"), "qsmpc_compute");
check("parties", sum?.row.many?.count === cohorts && sum?.row.channel === "mpc",
  `genomics' secure sum draws ${sum?.row.many?.count} parties on ${sum?.row.channel}; the run pools ${cohorts} cohorts by shares`);
const sum5 = find(rowsOf("genomics", {}, { qsms_parties: 5 }), "qsmpc_compute");
check("parties", sum5?.row.many?.count === 5, `a run reporting 5 parties to the sum draws ${sum5?.row.many?.count}`);
const psi = find(rowsOf("finance_aml"), "qsmpc_compute");
check("psi", !psi?.row.many && psi?.row.flow === "both" && psi?.row.channel === "classical"
  && /OPRF client/.test(psi?.row.a ?? "") && /OPRF server/.test(psi?.row.b ?? ""),
  "finance's PSI is not drawn as the OPRF exchange between the two banks (Bank A the client, Bank B the server) under the session key");

// The finance page's PSI among banks under MPC (Round 86): its banks, not the secure sum's configured parties.
const banks = Number(cfg.multi_party_psi?.parties);
const mpsi = find(rowsOf("finance_aml", { multiPsi: true }), "qsmpc_compute", (row) => row.many?.noun === "bank");
check("parties", mpsi?.row.many?.count === banks && mpsi?.row.channel === "mpc" && /garbled circuit/.test(mpsi?.row.b ?? ""),
  `finance's PSI under MPC draws ${mpsi?.row.many?.count} ${mpsi?.row.many?.noun ?? "parties"}; the control runs it among ${banks} banks in one garbled circuit`);
const mpsi4 = find(rowsOf("finance_aml", { multiPsi: true, multiPsiParties: 3 }, { mpsi_parties: 4 }), "qsmpc_compute", (row) => row.many?.noun === "bank");
check("parties", mpsi4?.row.many?.count === 4, `a PSI run reporting 4 banks draws ${mpsi4?.row.many?.count}`);
const mpsi5 = find(rowsOf("finance_aml", { multiPsi: true, multiPsiParties: 5 }), "qsmpc_compute", (row) => row.many?.noun === "bank");
check("parties", mpsi5?.row.many?.count === 5, `the control set to 5 banks draws ${mpsi5?.row.many?.count} before a run`);

// 4. The inference's client.
const clientOf = (usecase) => {
  const r = find(rowsOf(usecase), "private_inference", (row) => row.channel === "fhe")?.row;
  return r ? (/encrypts/.test(r.a ?? "") ? "a" : /encrypts/.test(r.b ?? "") ? "b" : "?") : "none";
};
check("client", clientOf("finance_aml") === "b", `finance's CKKS client is side ${clientOf("finance_aml")}; the input is Bank B's transaction`);
check("client", clientOf("medical_fl") === "a", `medical's CKKS client is side ${clientOf("medical_fl")}; the input is the hospital's`);
check("client", clientOf("genomics") === "a", `genomics' CKKS client is side ${clientOf("genomics")}; the input is the cohort's`);
// Telecom's IDS stage (Round 86, batch 4): the carrier's held-out row is what the CKKS half encrypts.
const idsFhe = find(rowsOf("telecom_ids"), "qml_ids", (row) => row.channel === "fhe")?.row;
check("client", /encrypts/.test(idsFhe?.a ?? ""), `telecom's CKKS client is not the carrier (side a): ${idsFhe?.a ?? "no CKKS row"}`);

// 5. No quantum lane under PQC-only.
for (const usecase of Object.keys(m.USECASE_SPECS)) {
  const q = rowsOf(usecase, { qkd: "pqc-only" }).filter(({ row }) => row.channel === "quantum");
  check("pqc-only", q.length === 0, `${usecase} still draws ${q.map((r) => r.s.stageId).join(", ")} under a PQC-only profile`);
}

// 6. The legend: the lanes drawn, and the key bus where the session key is read.
const legend = (usecase, config = {}) => m.drawnChannels(usecase, config);
{
  const l = legend("satellite_comms");
  check("legend", !l.lanes.includes("fhe") && !l.lanes.includes("mpc") && !l.keyBus,
    `satellite_comms' legend lists ${[...l.lanes, ...(l.keyBus ? ["key bus"] : [])].join(", ")}; it draws no CKKS, MPC or key lane`);
  // Telecom's IDS stage runs CKKS and a garbled circuit since round86-batch3 (drawn since batch 4), and reads no key.
  const t = legend("telecom_ids");
  check("legend", t.lanes.includes("fhe") && t.lanes.includes("mpc") && !t.keyBus,
    `telecom_ids' legend lists ${[...t.lanes, ...(t.keyBus ? ["key bus"] : [])].join(", ")}; it draws its IDS stage's CKKS and MPC lanes and no key bus`);
  const ids = rowsOf("telecom_ids").filter(({ s }) => s.stageId === "qml_ids").map(({ row }) => row.channel);
  check("legend", ids.includes("fhe") && ids.includes("mpc"), `telecom's IDS stage draws ${ids.join(", ")}; it runs CKKS and a garbled circuit`);
}
for (const usecase of Object.keys(m.USECASE_SPECS)) {
  const l = legend(usecase);
  // Only the PSI and the lending check read the session key (Round 84; the lending check since Round 86): the federated masks' seeds are agreed per pair of
  // clients by X25519, so a federated stage must not draw the key bus.
  const readsKey = rowsOf(usecase).some(({ s, row }) => (s.stageId === "qsmpc_compute" && row.channel === "classical") || (s.stageId === "private_liquidation" && row.channel === "fhe"));
  check("legend", l.keyBus === readsKey,
    `${usecase}'s legend ${l.keyBus ? "lists" : "omits"} the key bus, and ${readsKey ? "a" : "no"} stage reads the session key`);
  check("legend", !legend(usecase, { qkd: "pqc-only" }).lanes.includes("quantum"),
    `${usecase}'s legend lists a quantum lane under a PQC-only profile`);
}
check("legend", legend("genomics").keyBus === false && legend("genomics", { qsmpcOp: "psi" }).keyBus === true,
  "genomics' key bus does not follow its QSMPC op: none for the secure sum, one for the PSI");
check("legend", legend("medical_fl").keyBus === false,
  "medical's legend lists the key bus, but its federated masks take their seeds from ML-KEM-768 with X25519, not the session key");
for (const usecase of Object.keys(m.USECASE_SPECS)) {
  const fed = rowsOf(usecase).filter(({ s, row }) => s.stageId === "federated_training" && m.consumesSessionKey(s, row));
  check("legend", fed.length === 0, `${usecase}: the key bus reaches federated_training, which reads no session key`);
}

// 7. The caption.
for (const usecase of Object.keys(m.USECASE_SPECS)) {
  const infers = rowsOf(usecase).some(({ s }) => s.stageId === "private_inference");
  const cap = m.captionOf(usecase);
  check("caption", /MPC-FHE hybrid/.test(cap) === infers,
    `${usecase}'s caption ${infers ? "omits" : "claims"} the MPC-FHE inference, which its run ${infers ? "performs" : "does not perform"}`);
  check("caption", !/quantum channel is simulated/.test(m.captionOf(usecase, { qkd: "pqc-only" })),
    `${usecase}'s caption describes a simulated quantum channel under a PQC-only profile`);
}
check("caption", /garbled circuit on the two shares/.test(m.captionOf("telecom_ids")) && !/MPC-FHE hybrid/.test(m.captionOf("telecom_ids")),
  "telecom's caption does not say its IDS stage takes the argmax in a garbled circuit on shares, or claims the decrypted-score hybrid");
check("caption", !/garbled circuit on the two shares/.test(m.captionOf("satellite_comms")),
  "the satellite's caption claims an encrypted IDS tier");
check("caption", !/WAN/.test(m.captionOf("satellite_comms")) && !/WAN/.test(m.captionOf("satellite_comms", { qkd: "pqc-only" })),
  "the satellite's caption puts it and its ground station on a WAN");

// 8. A canvas for every entry in the E2E page's selector (pages/Orchestration.tsx: the use cases,
//    then the generic demo).
for (const id of [...m.USECASES.map((u) => u.id), "demo"])
  check("e2e", id in m.USECASE_SPECS, `the E2E selector offers ${id}, and the canvas has no spec for it`);

// 9. The badge word of a designed outcome.
for (const [uc, spec] of Object.entries(m.USECASE_SPECS)) {
  for (const s of spec.steps) {
    if (!s.ok) continue;
    const word = m.failWordOf(s);
    check("fail-word", word !== "failed", `${uc} ${s.stageId}: an outcome the model produces by design is badged "failed"`);
    if (s.stageId === "qsdc_telemetry") check("fail-word", word === "withheld", `${uc}: QSDC withheld is badged "${word}"`);
    if (["qkd_key_agreement", "satellite_qkd"].includes(s.stageId))
      check("fail-word", word === "no key", `${uc} ${s.stageId}: a zero finite key is badged "${word}"`);
  }
}
check("fail-word", m.failWordOf({ stageId: "x" }) === "failed", "a step with no word of its own is not badged \"failed\"");

// 10. The lending canvas's modelled FHEVM view.
{
  const spec = m.FHEVM_SPEC;
  const rows = spec.steps.map((s) => ({ s, row: m.canvasRow("defi_lending", s, m.kindOf(s, {}), {}, {}) }));
  for (const { s, row } of rows) {
    check("fhevm", row.wide || row.a || row.b, `the modelled step ${s.stageId} has no component, lane or full-width row`);
    if (row.a && row.b) check("fhevm", !!row.flow && row.channel !== "none", `the modelled step ${s.stageId} has two sides and no lane`);
  }
  const runIds = new Set(Object.values(m.USECASE_SPECS).flatMap((u) => u.steps.map((s) => s.stageId)));
  const shared = spec.steps.filter((s) => runIds.has(s.stageId)).map((s) => s.stageId);
  check("fhevm", shared.length === 0, `the modelled view uses stage ids a run reports (${shared.join(", ")}), so a run could light it`);
  const l = m.drawnChannelsOf(spec, "defi_lending");
  check("fhevm", l.lanes.length > 0 && l.lanes.every((ch) => ch === "fhe" || ch === "mpc") && !l.keyBus,
    `the modelled view draws ${l.lanes.join(", ")}${l.keyBus ? " and the key bus" : ""}; only ciphertext and threshold-decryption lanes`);
  for (const ch of l.lanes) check("fhevm", typeof m.FHEVM_LEGEND[ch] === "string" && /modelled/.test(m.FHEVM_LEGEND[ch]),
    `the modelled view's ${ch} lane has no legend of its own, so it would read as the run's ${ch === "fhe" ? "CKKS ciphertext" : "MPC shares"}`);
  check("fhevm", /^Modelled from Zama's documentation/.test(m.FHEVM_CAPTION) && /No Zama code runs/.test(m.FHEVM_CAPTION)
    && /no Zama host is contacted/.test(m.FHEVM_CAPTION) && m.FHEVM_CAPTION.includes(m.FHEVM_READ),
    "the modelled view's caption does not say it is modelled, on which day it was read, and that nothing of Zama's runs");
  for (const [key, url] of Object.entries(m.FHEVM_SOURCES))
    check("fhevm", /^https:\/\/(docs\.zama\.org\/protocol\/|github\.com\/zama-ai\/)/.test(url), `the source ${key} is not Zama's own page: ${url}`);
  for (const w of ["euint64", "euint128"]) {
    const h = m.HCU[w], c = m.checkCost(w);
    check("fhevm", c.total === 3 * h.mulScalar + h.add + h.lt && c.sequential === h.mulScalar + h.add + h.lt
      && c.perTransaction === Math.floor(m.HCU_LIMIT.perTransaction / c.total) && c.sequential <= m.HCU_LIMIT.sequentialPerTransaction,
      `the ${w} check's HCU do not add up from Zama's per-operation figures: ${JSON.stringify(c)}`);
  }
  const label = (id, metrics) => spec.steps.find((s) => s.stageId === id)?.label(metrics, {}) ?? `(no modelled step ${id})`;
  const total = (24 * m.checkCost("euint64").total).toLocaleString("en-US");
  check("fhevm", label("fhevm_check", { lending_checks: 24 }).includes(`this run's 24 checks: ${total} HCU`) && !/this run/.test(label("fhevm_check", {})),
    "the modelled check's label does not give the run's checks and their HCU when the run has them, or gives them before a run");
  check("fhevm", /3 of 24 can be liquidated \(this run's count\)/.test(label("fhevm_decrypt", { lending_checks: 24, lending_flagged: 3 }))
    && !/can be liquidated/.test(label("fhevm_decrypt", {})),
    "the modelled decryption's label does not give the run's liquidations when it has them, or gives a count before a run");
}

if (failures.length) {
  console.error("check:use-case-canvas FAILED");
  for (const f of failures) console.error(`  - ${f}`);
  process.exit(1);
}
console.log(`check:use-case-canvas OK  ${Object.keys(m.USECASE_SPECS).length} use cases: every stage placed, the downlink `
  + "drawn down, the run's parties counted, the inference client on its side, no quantum lane under PQC-only, "
  + "a legend of the lanes drawn, a caption of what runs, a canvas for every E2E selector entry, "
  + "a designed outcome badged by what happened, and a modelled FHEVM view drawn as a model");
