// What the site's browser walks visit and press: one list, read by scripts/check_csp.mjs (every page under the
// Content-Security-Policy) and scripts/live_walk.mjs (every run, re-score, encrypted path and card checked for its
// result). Round 86, the owner's choice of 2026-12-02: when a page gains a button or a use case, it is added here once,
// and tests/test_r86_walk_targets.py fails until it is (each label must be one the source still prints, each use case
// one the app still routes, each QCNN page one that still offers the circuit under CKKS).
//
// It names no host: both walks take the site to walk as their first argument.

/** Every use case the app routes (web/src/lib/useCases.ts), in the sidebar's order. */
export const USE_CASES = ["finance_aml", "medical_fl", "genomics", "telecom_ids", "satellite_comms", "defi_lending"];

/** The buttons each use-case page must have pressed (2026-11-28), each one that starts a worker or a WebAssembly
 *  module and is there offline as in CI: a walk that presses none of them checked nothing there. Finance has no action
 *  button (its work is the run itself), so it must press none. Each is matched as the start of a label ("Send " is the
 *  BB84 photon run's "Send 400,000 pulses", and satellite's "Run all " its CKKS run over every row, whatever the
 *  counts). Several appear only after a run (the medical aggregation and the genomics threshold sum read the run's
 *  artifacts), so the live walk presses them after the page's run. */
export const MUST_PRESS = {
  finance_aml: [],
  medical_fl: ["Compare encrypted aggregation", "Run crop 1 under A2"],
  genomics: ["Sum under threshold BGV"],
  telecom_ids: ["Start the stream", "Send "],
  satellite_comms: ["Run all ", "Run the first row the per-row way"],
  defi_lending: ["Re-score the sample here"],
};

/** The validations page's buttons, each as the page prints it; a label not found is a failure (2026-11-28: "Run
 *  handshake" matched nothing, so neither it nor the other network-key buttons had been pressed). */
export const VALIDATIONS = ["Run ML-KEM", "Run ML-DSA", "Run BB84", "Run the ACVP cases", "Run the ML-DSA ACVP cases",
  "Run the handshake", "Run the key schedule",
  // The C2PA tool (Round 86, batch 24): the two buttons that need no file of the visitor's.
  "Sign a sample image drawn in this tab", "Run the RFC examples",
  // The second implementation (Round 86, batch 46, PQ24). It reports rather than throws on a browser without the
  // algorithms, so the walk presses it everywhere; on Chrome it does the comparison.
  "Compare implementations"];

/** The use cases whose inference select offers the trained QCNN under CKKS (QCNN_USECASES in usePipelineRun.ts). */
export const QCNN_CKKS = ["finance_aml", "medical_fl", "telecom_ids"];

/** The medical page's client-encoder card: its heading, its load button, and its run button, as the page prints them. */
export const ENCODER_CARD = { heading: "A client encoder with an encrypted head", load: "Load the 156 test images",
  run: "Encode and run the head under", bound: 1e-3 };

/** The secure-storage page's buttons (Round 86, batch 46), each as the page prints it. "Play the steps"
 *  is deliberately not here: it starts a timer the walk would navigate away from, and the Next step
 *  button covers the same code path without one. */
export const SECURE_STORAGE = ["Store (I.1)", "Renew (I.3)", "Retrieve (I.2)", "Full cycle", "Next step"];

/** The pages beside the use cases: `run` presses the page's Start, `tabs` clicks each tab, `settle` waits longer. */
export const OTHER_PAGES = [
  { path: "/" }, { path: "/value" }, { path: "/usecases" },
  { path: "/validations", click: VALIDATIONS },
  { path: "/orchestration", run: true, tabs: true },
  { path: "/secure-storage", click: SECURE_STORAGE },
  { path: "/walkthrough/", settle: 45000 },
  { path: "/no-such-page", notFound: true },
];

/** Every page the CSP walk visits, in its order: the pages above, with the use cases after the orchestration page. */
export const CSP_PAGES = [
  ...OTHER_PAGES.slice(0, 5),
  ...USE_CASES.map((uc) => ({ path: `/usecase/${uc}`, run: true, tabs: true, actions: true, mustPress: MUST_PRESS[uc] })),
  ...OTHER_PAGES.slice(5),
];
// The slice boundary is the orchestration page at index 4: everything before it keeps its order, the
// use cases follow, and the rest - the secure-storage page and the walkthrough - come after them. A
// page inserted anywhere but at the end of OTHER_PAGES moves that boundary, so the count is held by a
// test rather than by whoever edits next.
export const CSP_PAGE_COUNT = OTHER_PAGES.length + USE_CASES.length;

/** Which other buttons on a use-case page both walks press, as regular-expression sources (case-insensitive): the start
 *  of a label that runs or loads something, and the words that mark a button not to press. The two Lattigo worker
 *  buttons, the DeFi QCNN's re-score, the medical BFV budget meter and the telecom QRNG stream and BB84 photon run begin
 *  with none of the verbs, so they are named. The CSP walk presses each under the policy; the live walk presses each
 *  after the run and reads what it added (the owner's choice of 2026-12-02). */
export const ACTION_START = "^(Run|Load|Compute|Check|Score|Aggregate|Train|Simulate|Fetch|Verify|Federate|Compare encrypted aggregation"
  + "|Sum under threshold BGV|Show D1 v2|Re-score the sample here|Encrypt and read the budget|Start the stream|Send [0-9,]+ pulses)\\b";
export const ACTION_SKIP = "download|reset|stop|pause|cancel|clear";
// "Show D1 v2" (Round 86, batch 46): the genomics Models panel's D1 v2 tab, published 2026-12-19, opens its card with it,
// and the card's "Run the twelve windows' model under CKKS" then starts with a verb above. Both walks press it as they go
// through the tabs; it is not in MUST_PRESS, whose labels the live walk presses without opening a tab first.

/** Where a label above is built by a template, the source text that builds it, so the gate can find it in web/src;
 *  every other label is looked for as written. */
export const LABEL_SOURCES = {
  "Run crop 1 under A2": "Run crop ${pick + 1} under ${set}",
  "Send ": "Send {PULSES",
  "Run all ": "Run all ${",
};

/** Hosts a use-case run may reach besides the site itself: the Hub, which serves the published models and their
 *  samples, and its CDN. Anything else is a failure of the client-side claim, as is any request but GET or HEAD. */
export const ALLOWED_HOSTS = [/^huggingface\.co$/, /^([a-z0-9-]+\.)*hf\.co$/];
