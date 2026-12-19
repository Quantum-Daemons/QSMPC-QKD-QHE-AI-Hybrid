import { useEffect, useMemo, useRef, useState } from "react";
import SsnArchitecture from "../components/qkdn/SsnArchitecture";
import {
  type ProcedureName,
  type StoreState,
  type Topology,
  type WalkedStep,
  KeyPool,
  PROCEDURES,
  fullCycle,
  stepsMatchTheAppendix,
  walkRenewing,
  walkRetrieving,
  walkStoring,
} from "../lib/qkdn/procedures";
import { FIELDS, chunkBytes, combineElement, everySecretFits, splitElement } from "../lib/qkdn/shamir";
import { BYTES_PER_GB, Y3808_RATES, hoursOfKeyFor, renewalCeiling, tierFor } from "../lib/qkdn/keyBudget";

/**
 * A model of ITU-T Y.3808's functional architecture, walked in the browser.
 *
 * WHAT THIS PAGE CLAIMS, AND WHAT IT DOES NOT. Y.3808 (09/2024) clause 8.1 says that Shamir's (k, n)
 * scheme "ensures information theoretic confidentiality of storage" PROVIDED corrupted shareholders
 * number fewer than k AND shares travel over private channels. Both conditions are printed beside the
 * claim here, because without them it is not the Recommendation's claim. Clause 8.3 is equally plain
 * that integrity is not included: "the correctness of the data must inevitably be computational". So
 * this page demonstrates the threshold and the key accounting, and demonstrates the absence of
 * integrity just as deliberately.
 *
 * The key pool is filled from the platform CSPRNG. It is not a QKD key, this is not a QKD network, and
 * no key management entity is contacted. The one-time pad over a CSPRNG pad is computationally secure
 * whatever the arithmetic says, which is the honest label.
 */

const SAMPLE = "A patient record, split across four shareholders and moved under pads from the key pool.";

type Phase = "idle" | "stored" | "renewed" | "retrieved";

export default function SecureStorage() {
  const [k, setK] = useState(3);
  const [n, setN] = useState(5);
  const [sameNode, setSameNode] = useState(false);
  const [text, setText] = useState(SAMPLE);
  const [poolKB, setPoolKB] = useState(64);
  const [confidentiality, setConfidentiality] = useState<"high" | "moderate">("high");

  const [steps, setSteps] = useState<WalkedStep[]>([]);
  const [which, setWhich] = useState<ProcedureName | null>(null);
  const [cursor, setCursor] = useState(-1);
  const [phase, setPhase] = useState<Phase>("idle");
  const [recovered, setRecovered] = useState<string | null>(null);
  const [spent, setSpent] = useState(0);
  const [poolLeft, setPoolLeft] = useState<number | null>(null);
  const [note, setNote] = useState<string | null>(null);

  const stateRef = useRef<StoreState | null>(null);
  const poolRef = useRef<KeyPool | null>(null);
  const timer = useRef<number | null>(null);

  const data = useMemo(() => new TextEncoder().encode(text), [text]);
  const topology: Topology = useMemo(() => ({
    k,
    n,
    sameTrustedNode: sameNode,
    retrieveFrom: Array.from({ length: k }, (_, i) => i + 1),
  }), [k, n, sameNode]);

  const shape = useMemo(() => stepsMatchTheAppendix(), []);
  const holding = phase === "idle" ? [] : Array.from({ length: n }, (_, i) => i + 1);
  const active = cursor >= 0 && cursor < steps.length ? steps[cursor] : null;

  const freshPool = () => {
    const p = KeyPool.random(poolKB * 1024);
    poolRef.current = p;
    setPoolLeft(p.remaining);
    return p;
  };

  const show = (name: ProcedureName, walked: WalkedStep[], keySpent: number) => {
    setWhich(name);
    setSteps(walked);
    setCursor(walked.length ? 0 : -1);
    setSpent((s) => s + keySpent);
    setPoolLeft(poolRef.current?.remaining ?? null);
  };

  const stop = () => {
    if (timer.current !== null) {
      window.clearInterval(timer.current);
      timer.current = null;
    }
  };

  // Leaving the page mid-play must stop the play. Without this the interval outlives the route and
  // keeps setting state on a component that is gone - which the CSP walk would find by pressing Play
  // and navigating, and a visitor would find by clicking the sidebar.
  useEffect(() => stop, []);

  const doStore = () => {
    stop();
    const pool = freshPool();
    setSpent(0);
    setRecovered(null);
    const { walk, state } = walkStoring(data, pool, topology);
    stateRef.current = state;
    setPhase(walk.exhaustedAt === undefined ? "stored" : "idle");
    setNote(walk.exhaustedAt === undefined ? null
      : `The pool ran out at step ${walk.exhaustedAt}. Nothing was stored, and no weaker cipher was substituted.`);
    show("I.1 storing", walk.steps, walk.keySpent);
  };

  const doRenew = () => {
    stop();
    if (!stateRef.current) return;
    const { walk, state } = walkRenewing(stateRef.current);
    stateRef.current = state;
    setPhase("renewed");
    setNote("Every share changed; the secret behind them did not. An older share no longer combines with these.");
    show("I.3 renewing", walk.steps, walk.keySpent);
  };

  const doRetrieve = () => {
    stop();
    if (!stateRef.current || !poolRef.current) return;
    const { walk, recovered: got } = walkRetrieving(stateRef.current, poolRef.current, topology);
    setPhase("retrieved");
    setRecovered(got ? new TextDecoder().decode(got) : null);
    setNote(got
      ? null
      : `The agent could not rebuild the data: ${topology.retrieveFrom.length} shareholders answered and the threshold is ${k}.`);
    show("I.2 retrieving", walk.steps, walk.keySpent);
  };

  const doCycle = () => {
    stop();
    const pool = freshPool();
    setSpent(0);
    const out = fullCycle(data, pool, topology);
    stateRef.current = null;
    setPhase("retrieved");
    setRecovered(out.recovered ? new TextDecoder().decode(out.recovered) : null);
    setNote(out.recovered
      ? "Stored, renewed and retrieved. The bytes that came back are the bytes that went in."
      : "The cycle did not return the data; read the steps below for where it stopped.");
    const all = [...out.storing.steps, ...out.renewing.steps, ...out.retrieving.steps];
    setWhich("I.1 storing");
    setSteps(all);
    setCursor(0);
    setSpent(out.storing.keySpent + out.retrieving.keySpent);
    setPoolLeft(pool.remaining);
  };

  const play = () => {
    stop();
    if (!steps.length) return;
    setCursor(0);
    timer.current = window.setInterval(() => {
      setCursor((c) => {
        if (c + 1 >= steps.length) {
          stop();
          return c;
        }
        return c + 1;
      });
    }, 700);
  };

  // The threshold, shown rather than asserted: k-1 shares and four candidate secrets.
  const demo = useMemo(() => {
    const field = "2^127-1" as const;
    const prime = FIELDS[field];
    const secret = BigInt("0x53746f726564536563726574") % prime;
    const { shares } = splitElement(secret, k, n, field);
    const known = shares.slice(0, Math.max(k - 1, 0));
    const candidates = [secret, 0n, 1n, prime - 1n];
    const rows = candidates.map((c) => {
      const fitted = everySecretFits(known, c, n, field);
      const agrees = fitted !== null && known.every((s) => fitted.find((f) => f.x === s.x)?.y === s.y);
      return { candidate: c, agrees };
    });
    const kMinusOne = known.length ? combineElement(known, field) : 0n;
    return { secret, known, rows, leaks: kMinusOne === secret };
  }, [k, n]);

  const budget = useMemo(() => {
    const perGB = hoursOfKeyFor(100 * BYTES_PER_GB, Y3808_RATES.storagePerTrustedNode);
    // Appendix II prints its ceiling for four shareholders, so the comparison is run on four. The
    // reader's own n gets its own line below rather than being compared to a figure not printed for it.
    const ceiling = renewalCeiling(Y3808_RATES.storagePerTrustedNode, 10, 4);
    const yours = renewalCeiling(Y3808_RATES.storagePerTrustedNode, 10, Math.max(n, 2));
    const tier = tierFor(data.length, n, confidentiality, (poolLeft ?? poolKB * 1024));
    const thisStore = hoursOfKeyFor(data.length * n, Y3808_RATES.storagePerTrustedNode);
    return { perGB, ceiling, yours, tier, thisStore };
  }, [n, confidentiality, data.length, poolLeft, poolKB]);

  return (
    <div>
      <h1 className="page-title">Quantum secure storage</h1>
      <p className="page-sub">
        {"Shamir shares moved under one-time pads from a key pool, walked through the three operational "}
        {"procedures of ITU-T Y.3808 (09/2024) Appendix I. Everything runs in this tab."}
      </p>

      <div className="note">
        <strong>{"What this is."}</strong>{" "}
        {"A model after Y.3808's functional architecture, not an implementation of it and not a "}
        {"conformance claim. The key pool is filled from your browser's CSPRNG: it is not a QKD key, "}
        {"there is no QKD link and no key management entity is contacted. A pad over a CSPRNG pad is "}
        {"computationally secure whatever the arithmetic says."}
      </div>

      <div className="card">
        <h2>Set up the store</h2>
        <div className="grid cols-2">
          <label>
            {"Threshold k"}
            <input type="number" min={1} max={n} value={k}
              onChange={(e) => setK(Math.max(1, Math.min(n, Number(e.target.value) || 1)))} />
          </label>
          <label>
            {"Shareholders n"}
            <input type="number" min={1} max={8} value={n}
              onChange={(e) => {
                const v = Math.max(1, Math.min(8, Number(e.target.value) || 1));
                setN(v);
                if (k > v) setK(v);
              }} />
          </label>
          <label>
            {"Key pool (KiB)"}
            <input type="number" min={1} max={512} value={poolKB}
              onChange={(e) => setPoolKB(Math.max(1, Math.min(512, Number(e.target.value) || 1)))} />
          </label>
          <label>
            {"Confidentiality, as the operator classifies it"}
            <select value={confidentiality} onChange={(e) => setConfidentiality(e.target.value as "high" | "moderate")}>
              <option value="high">{"high - a pad per share"}</option>
              <option value="moderate">{"moderate - the AES-QKD hybrid"}</option>
            </select>
          </label>
        </div>
        <label>
          {"The data to store"}
          <textarea rows={2} value={text} onChange={(e) => setText(e.target.value)} />
        </label>
        <label>
          <input type="checkbox" checked={sameNode} onChange={(e) => setSameNode(e.target.checked)} />{" "}
          {"The agent and shareholder 1 share a trusted node (steps 6, 7, 8 and 9 then need no pad)"}
        </label>
        <div className="btn-row">
          <button className="btn" onClick={doStore}>{"Store (I.1)"}</button>
          <button className="btn ghost" onClick={doRenew} disabled={phase === "idle"}>{"Renew (I.3)"}</button>
          <button className="btn ghost" onClick={doRetrieve} disabled={phase === "idle"}>{"Retrieve (I.2)"}</button>
          <button className="btn" onClick={doCycle}>{"Full cycle"}</button>
          <button className="btn ghost" onClick={play} disabled={!steps.length}>{"Play the steps"}</button>
        </div>
      </div>

      <SsnArchitecture n={n} sameTrustedNode={sameNode} active={active} holding={holding} />

      {note && <div className="note">{note}</div>}

      {steps.length > 0 && (
        <div className="card">
          <h2>
            {"Appendix I, step by step"}{which ? ` - ${which}` : ""}
          </h2>
          <div className="btn-row">
            <button className="btn ghost" onClick={() => setCursor((c) => Math.max(0, c - 1))}
              disabled={cursor <= 0}>{"Previous step"}</button>
            <button className="btn ghost" onClick={() => setCursor((c) => Math.min(steps.length - 1, c + 1))}
              disabled={cursor >= steps.length - 1}>{"Next step"}</button>
            <span className="muted small">
              {`step ${cursor + 1} of ${steps.length}`}
            </span>
          </div>
          <table>
            <caption className="muted small">
              {"Paraphrased from Y.3808 Appendix I; the Recommendation's own wording is not reproduced. "}
              {"Key bytes are counted as the walk spends them."}
            </caption>
            <thead>
              <tr>
                <th scope="col">{"Step"}</th>
                <th scope="col">{"From"}</th>
                <th scope="col">{"To"}</th>
                <th scope="col">{"What it does"}</th>
                <th scope="col">{"What happened here"}</th>
                <th scope="col">{"Key bytes"}</th>
              </tr>
            </thead>
            <tbody>
              {steps.map((s, i) => (
                <tr key={`${s.from}-${s.n}-${i}`}
                  style={i === cursor ? { outline: "2px solid var(--accent-2)" } : undefined}>
                  <th scope="row">{s.n}</th>
                  <td>{s.from}</td>
                  <td>{s.to ?? "-"}</td>
                  <td>{s.says}{s.optional ? " (optional)" : ""}</td>
                  <td>{s.did}</td>
                  <td className="mono">{s.keyBytes}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            {`Key spent in this walk: ${spent} bytes.`}{" "}
            {poolLeft === null ? "" : `Pool remaining: ${poolLeft} bytes.`}
          </p>
          {recovered !== null && (
            <p>
              <strong>{"Retrieved: "}</strong>
              <span className="mono">{recovered}</span>{" "}
              {recovered === text
                ? <span style={{ color: "var(--accent-2)" }}>{"(identical to what went in)"}</span>
                : <span style={{ color: "var(--danger)" }}>{"(NOT identical)"}</span>}
            </p>
          )}
        </div>
      )}

      <div className="card">
        <h2>{"The threshold, demonstrated"}</h2>
        <p>
          {`With k = ${k} and n = ${n}, these are ${demo.known.length} shares - one short of the threshold. `}
          {"For each candidate secret below there is a polynomial that produces both that candidate and "}
          {"these shares, so the shares rule nothing out. That is the whole of the clause 8.1 claim."}
        </p>
        <table>
          <thead>
            <tr>
              <th scope="col">{"Candidate secret"}</th>
              <th scope="col">{"A consistent polynomial exists"}</th>
            </tr>
          </thead>
          <tbody>
            {demo.rows.map((r) => (
              <tr key={r.candidate.toString()}>
                <td className="mono">
                  {r.candidate === demo.secret ? "the real one" : `0x${r.candidate.toString(16).slice(0, 18)}`}
                </td>
                <td>{r.agrees ? "yes" : "no"}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">
          {demo.leaks
            ? "WARNING: the shares one short of the threshold reconstruct the secret, which means the sharing polynomial's degree is too low."
            : "Interpolating those shares on their own does not return the secret, so the polynomial really is of full degree."}
        </p>
        <div className="note">
          <strong>{"What the threshold does not give you."}</strong>{" "}
          {"Y.3808 clause 8.3: the correctness of the data must inevitably be computational. Alter one "}
          {"share and the agent rebuilds different data and reports no error. Nothing on this page "}
          {"detects a shareholder that answers with a changed share."}
        </div>
      </div>

      <div className="card">
        <h2>{"What it costs in key"}</h2>
        <p>
          {`A (${k}, ${n}) store moves ${n} shares, one pad each, so storing `}
          {`${data.length} bytes spends ${data.length * n} key bytes before anything is read back. `}
          {`At Y.3808's figure of ${Y3808_RATES.storagePerTrustedNode} kbit/s per trusted node that is `}
          {`${budget.thisStore.toExponential(2)} hours of accumulation.`}
        </p>
        <ul>
          <li>
            {`Appendix II's worked figure, reproduced: 100 GB of pad needs ${budget.perGB.toFixed(1)} hours `}
            {"at 100 kbit/s, which the Recommendation prints as 2,222."}
          </li>
          <li>
            {"Its renewal ceiling reproduces as well, on the three parameters it prints beside the figure "}
            {"- 100 kbit/s, ten years, four shareholders - once the key is divided among the twelve "}
            {`ordered pairs those four make rather than among the four: ${budget.ceiling.gb.toFixed(1)} GB `}
            {`against the ${budget.ceiling.printedGB} GB printed. Divided among the four holders it would `}
            {`be ${budget.ceiling.perShareholderGB.toFixed(0)} GB, three times too big. A pad is `}
            {"directional and clause 14 exchanges shares between holders, so the ordered pair is the "}
            {"thing that needs one - though the Recommendation gives the result rather than the division, "}
            {"so that last sentence is a reading of it."}
          </li>
          <li>
            {`For your own ${n} shareholders the same ten years would cap a store at `}
            {`${budget.yours.gb.toFixed(1)} GB. That is this page's arithmetic, not a figure from the `}
            {"Recommendation, which prints one only for four."}
          </li>
          <li>
            {`Your classification picks the tier: ${budget.tier.tier} - ${budget.tier.why}. `}
            {`It would spend ${budget.tier.keyBytes} key bytes and the guarantee is `}
            {`${budget.tier.guarantee}. `}
            {budget.tier.poolCovers ? "The pool covers it." : "The pool does NOT cover it."}
          </li>
        </ul>
        <p className="muted small">
          {"Appendix II, on the hybrid: it expands the key size but compromises computational security. "}
          {"When the pool cannot cover a pad this page stops and says so; it does not quietly switch."}
        </p>
      </div>

      <div className="card">
        <h2>{"Provenance"}</h2>
        <ul className="muted small">
          <li>
            {"ITU-T Y.3808 (09/2024), Integration of quantum key distribution network and secure storage "}
            {"network. Clause 8.1 secret sharing, 8.2 private channels over a QKDN, 8.3 integrity, "}
            {"clause 10 the functional elements, clause 14 the routing of shares, Appendix I the three "}
            {"procedures, Appendix II the key budget. Freely downloadable from the ITU."}
          </li>
          <li>
            {`Field: 2^127-1, a Mersenne prime, carrying ${chunkBytes("2^127-1")} bytes per element. The `}
            {"NICT line of work this follows uses Mersenne prime fields rather than the byte-wise GF(256) "}
            {"of most secret-sharing libraries."}
          </li>
          <li>
            {`The appendix's shape is held by a gate: ${Object.entries(PROCEDURES)
              .map(([name, list]) => `${name} ${list.length} steps`).join(", ")}.`}{" "}
            {shape.ok ? "It matches." : `It does NOT match: ${shape.detail.join("; ")}`}
          </li>
        </ul>
      </div>
    </div>
  );
}
