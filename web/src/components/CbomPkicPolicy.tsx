// The CBOM read under a policy in the PKI Consortium's CBOM policy format (Round 86, SB12; the owner's choice of
// 2026-12-03): the working group's example policy for NIST IR 8547 by default, or a policy file the reader picks,
// read in the tab and sent nowhere. It shows the matched rule, the policy's own word for the status on the panel's
// date, the source, the version, the digests and the date the files were read; the logic is web/src/lib/pkicPolicy.ts.
import { useEffect, useMemo, useState } from "react";
import { downloadJSON } from "../lib/export";
import { sha256Hex, type CbomDoc } from "../lib/cbomReport";
import {
  displayRows, findingsFor, ir8547AsPkicPolicy, loadPolicy, PKIC, policyHeader, policyResult, type LoadedPolicy,
} from "../lib/pkicPolicy";

const BASE = `${import.meta.env.BASE_URL}cbom/pkic/`;

interface Props {
  doc: CbomDoc;
  file: string;
  cbomSha256: string;
  date: string;
}

async function fetchBytes(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
  return r.arrayBuffer();
}

function parse(buf: ArrayBuffer, what: string): unknown {
  try {
    return JSON.parse(new TextDecoder().decode(buf));
  } catch {
    throw new Error(`${what} is not JSON`);
  }
}

/** The working group's example policy and its classification set, as this build vendored them. */
async function loadExample(): Promise<LoadedPolicy> {
  const [pBuf, cBuf] = await Promise.all([fetchBytes(BASE + PKIC.policyFile), fetchBytes(BASE + PKIC.classificationFile)]);
  const [pSha, cSha] = await Promise.all([sha256Hex(pBuf), sha256Hex(cBuf)]);
  if (pSha !== PKIC.policySha256) throw new Error(`the served ${PKIC.policyFile} is not the file this build vendored`);
  return loadPolicy(parse(pBuf, PKIC.policyFile), PKIC.policyFile, pSha, { doc: parse(cBuf, PKIC.classificationFile), sha256: cSha });
}

export default function CbomPkicPolicy({ doc, file, cbomSha256, date }: Props) {
  const [loaded, setLoaded] = useState<LoadedPolicy | null>(null);
  const [origin, setOrigin] = useState<"example" | "yours">("example");
  const [error, setError] = useState<string | null>(null);
  const [own, setOwn] = useState<File | null>(null);
  const [ownSet, setOwnSet] = useState<File | null>(null);

  const useExample = () => {
    setError(null);
    loadExample().then((l) => { setLoaded(l); setOrigin("example"); }).catch((e: Error) => setError(e.message));
  };
  useEffect(useExample, []);

  const readYours = async () => {
    setError(null);
    if (!own) { setError("pick a policy file first"); return; }
    try {
      const pBuf = await own.arrayBuffer();
      const set = ownSet ? await ownSet.arrayBuffer() : null;
      const l = loadPolicy(parse(pBuf, own.name), own.name, await sha256Hex(pBuf),
        set ? { doc: parse(set, ownSet!.name), sha256: await sha256Hex(set) } : null);
      setLoaded(l);
      setOrigin("yours");
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const findings = useMemo(() => (loaded ? findingsFor(loaded, doc, file, date) : []), [loaded, doc, file, date]);
  const rows = useMemo(() => (loaded ? displayRows(loaded, findings) : []), [loaded, findings]);
  const summary = useMemo(() => {
    const out: Record<string, number> = {};
    for (const f of findings) out[f.status] = (out[f.status] ?? 0) + 1;
    return Object.entries(out);
  }, [findings]);
  const names = useMemo(() => Object.fromEntries(doc.components.map((c) => [c["bom-ref"], c.name])), [doc]);
  const head = loaded ? policyHeader(loaded, origin === "example" ? PKIC.read : "read in this tab") : null;

  return (
    <div style={{ marginTop: 16 }}>
      <h3 style={{ marginTop: 0 }}>Read under a policy in the PKI Consortium&apos;s CBOM format</h3>
      <p>
        The PKI Consortium&apos;s CBOM working group publishes a policy format and an example policy that applies NIST IR 8547 (final) to the algorithms a CBOM names, marked
        {" "}<em>illustrative</em> and &ldquo;not advice&rdquo; (<a href={PKIC.repo} target="_blank" rel="noreferrer">pkic/cbom</a>, MIT). This applies a policy the way the group&apos;s
        evaluator does: each name is looked up in the policy&apos;s classification, the first rule whose conditions hold is the matched rule, and the status is the
        policy&apos;s own word for the date above. A name the classification does not carry stays unclassified. It is the policy&apos;s output, not this page&apos;s judgement.
      </p>
      {error && <p className="small" role="alert"><strong>Not read:</strong> {error}</p>}
      {head && (
        <ul className="small" style={{ listStyle: "none", paddingLeft: 0 }}>
          <li>Policy: <span className="mono">{head.policyId}</span>, version {head.version}, SHA-256 <span className="mono" style={{ wordBreak: "break-all" }}>{head.digest}</span></li>
          <li>Classification: {head.classification ? <span className="mono" style={{ wordBreak: "break-all" }}>{head.classification}</span> : "the policy's own entries"}</li>
          <li>Source the policy names: {head.source}</li>
          <li>
            {origin === "example"
              ? <>As the working group published the files at commit <span className="mono">{PKIC.commit.slice(0, 7)}</span>, read on {head.read}.</>
              : <>The files you picked, read in this tab; nothing is sent.</>}
          </li>
        </ul>
      )}
      {loaded && (
        <>
          <ul className="small" style={{ listStyle: "none", paddingLeft: 0 }}>
            {summary.map(([status, n]) => <li key={status}><span className="tag">{status}</span> {n}</li>)}
          </ul>
          <div style={{ overflowX: "auto" }}>
            <table className="table">
              <thead><tr><th scope="col">Algorithm</th><th scope="col" style={{ minWidth: 230 }}>Matched rule</th><th scope="col">On {date}</th><th scope="col">Next transition</th></tr></thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.asset}>
                    <th scope="row" style={{ textAlign: "left", fontWeight: 500 }}>{r.value}</th>
                    <td>{r.rule}</td>
                    <td><span className="tag">{r.status}</span></td>
                    <td>{r.next || "none"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      <div className="btn-row" style={{ marginTop: 10, flexWrap: "wrap", alignItems: "center" }}>
        <label className="small" htmlFor="pkic-own-policy">Your own policy (JSON)</label>
        <input id="pkic-own-policy" type="file" accept=".json,application/json" onChange={(e) => setOwn(e.target.files?.[0] ?? null)} />
        <label className="small" htmlFor="pkic-own-set">and its classification set, if it names one</label>
        <input id="pkic-own-set" type="file" accept=".json,application/json" onChange={(e) => setOwnSet(e.target.files?.[0] ?? null)} />
        <button className="btn ghost" onClick={readYours} disabled={!own}>Read under your policy</button>
        {origin === "yours" && <button className="btn ghost" onClick={useExample}>Back to the working group&apos;s example</button>}
      </div>
      <div className="btn-row" style={{ marginTop: 10, flexWrap: "wrap" }}>
        <button className="btn ghost" disabled={!loaded}
          onClick={() => loaded && downloadJSON(policyResult(loaded, doc, file, cbomSha256, date), `qsh-cbom-pkic-result-${date}.json`)}>
          ⬇ This result (pkic.cbom.policy-result JSON)
        </button>
        <button className="btn ghost" onClick={() => downloadJSON(ir8547AsPkicPolicy(names), "qsh-ir8547.policy.json")}>
          ⬇ This page&apos;s IR 8547 reading as a policy (pkic.cbom.policy JSON)
        </button>
      </div>
    </div>
  );
}
