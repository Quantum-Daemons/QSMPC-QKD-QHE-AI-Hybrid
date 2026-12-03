// C2PA 2.5 manifests signed with ML-DSA-65, made and checked in the visitor's tab (Round 86, batch 24, AI5; the owner's
// choice of 2026-12-02). The cryptography is web/src/lib/c2pa/; the modules load on click.
import { useState } from "react";
import { downloadBlob } from "../lib/export";
import type { DigitalSourceType, Validation } from "../lib/c2pa/manifest";
import type { KatResult } from "../lib/c2pa/kat";
import type { CheckResult, SignResult } from "../lib/c2pa/tool";
import StageBadge from "./StageBadge";

const SOURCE_TYPES: { key: DigitalSourceType; label: string }[] = [
  { key: "trainedAlgorithmicMedia", label: "made by a generative AI model (trainedAlgorithmicMedia)" },
  { key: "compositeWithTrainedAlgorithmicMedia", label: "a composite with AI-made parts (compositeWithTrainedAlgorithmicMedia)" },
  { key: "algorithmicMedia", label: "made by an algorithm with no trained model (algorithmicMedia)" },
  { key: "digitalCreation", label: "made by a person with digital tools (digitalCreation)" },
];

async function bytesOf(f: File): Promise<Uint8Array> {
  return new Uint8Array(await f.arrayBuffer());
}

function Codes({ v }: { v: Validation }) {
  const rows = [
    ...v.success.map((s) => ({ ...s, kind: "success" })),
    ...v.informational.map((s) => ({ ...s, kind: "informational" })),
    ...v.failure.map((s) => ({ ...s, kind: "failure" })),
  ];
  return (
    <div style={{ overflowX: "auto" }}>
      <table className="table small" style={{ marginTop: 8 }}>
        <thead><tr><th scope="col">Status code (C2PA 2.5 section 15)</th><th scope="col">Kind</th><th scope="col">About</th><th scope="col">What it means here</th></tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              <th scope="row" className="mono" style={{ textAlign: "left", fontWeight: 500 }}>{r.code}</th>
              <td style={{ color: r.kind === "failure" ? "var(--danger)" : r.kind === "success" ? "var(--accent-2)" : undefined }}>{r.kind}</td>
              <td className="mono" style={{ overflowWrap: "anywhere" }}>{r.about}</td>
              <td>{r.explanation}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Verdict({ v }: { v: Validation }) {
  return (
    <p className="small" style={{ marginBottom: 0 }}>
      {v.valid
        ? <><strong>Valid, not trusted:</strong> every check that can pass here passed; this tab holds no trust list, so the signer is untrusted here.</>
        : <><strong style={{ color: "var(--danger)" }}>Not valid:</strong> {v.failure.map((f) => f.code).join(", ")}.</>}
      {v.digitalSourceType && <> Its c2pa.created action says: <span className="mono" style={{ overflowWrap: "anywhere" }}>{v.digitalSourceType}</span>.</>}
      {v.signer && <> Signed with {v.signer.algorithm} by &ldquo;{v.signer.subject}&rdquo;, a certificate valid {v.signer.notBefore.toISOString().slice(0, 10)} to {v.signer.notAfter.toISOString().slice(0, 10)}.</>}
    </p>
  );
}

export default function C2paTool() {
  const [dst, setDst] = useState<DigitalSourceType>("trainedAlgorithmicMedia");
  const [own, setOwn] = useState<File | null>(null);
  const [signed, setSigned] = useState<SignResult | null>(null);
  const [toCheck, setToCheck] = useState<File | null>(null);
  const [sidecar, setSidecar] = useState<File | null>(null);
  const [checked, setChecked] = useState<CheckResult | null>(null);
  const [kat, setKat] = useState<KatResult | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async (what: string, f: () => Promise<void>) => {
    setBusy(what);
    setError(null);
    try {
      await f();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };
  const sign = (bytes: Uint8Array, name: string) => run("sign", async () => {
    const tool = await import("../lib/c2pa/tool");
    setSigned(tool.signFile(bytes, name, dst));
  });

  return (
    <div className="card" id="c2pa">
      <h3>C2PA 2.5 manifest signed with ML-DSA-65 <StageBadge kind="real" /></h3>
      <p>
        Builds a C2PA 2.5 manifest for a file and signs its claim with ML-DSA-65, which C2PA 2.5 lists among its claim-signature
        algorithms (section 12.3.1, by way of RFC 9964), here in the tab: the file is not uploaded and nothing is fetched. Each file
        gets a new key and a self-signed certificate made for it alone, and the tab overwrites the key&apos;s seed once the file is
        signed and keeps no copy, so the manifest names no person or organisation. No trust list holds the certificate, so a
        validator that uses the C2PA Trust List can call such a manifest valid at most, not trusted (C2PA 2.5 section 13.3).
      </p>
      <p className="small muted">
        A PNG or a JPEG gets the manifest inside it (a caBX chunk, Appendix A.3.2; APP11 segments, A.3.1), and a .txt file at its
        end as invisible Unicode variation selectors (Appendix A.8, which C2PA marks as under review; many systems strip such
        characters when text is copied); any other file gets it beside it, as a .c2pa file. The
        manifest says what the file is in its c2pa.created action, as you choose below; it does not check that this is true. This is
        not a statement of conformance to C2PA, nor of compliance with any law.
      </p>
      <p className="small muted">
        Checked outside this tab with the C2PA SDK&apos;s own command-line tool, c2patool 0.29.0: the same store signed with Ed25519
        instead (which C2PA 2.5 also lists; a test builds both from the same code) reads as valid, not trusted, in a PNG, a JPEG and a sidecar. In
        the ML-DSA-65 store it matches every assertion and the data hash but cannot check the claim signature
        (algorithm.unsupported), as the SDK reads no ML-DSA yet; its build leaves out the SDK&apos;s plain-text handler, so it does not
        read the .txt embedding at all.
      </p>

      <div className="btn-row" style={{ alignItems: "center", flexWrap: "wrap" }}>
        <label className="small" htmlFor="c2pa-dst">The file is</label>
        <select id="c2pa-dst" value={dst} onChange={(e) => setDst(e.target.value as DigitalSourceType)}>
          {SOURCE_TYPES.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}
        </select>
      </div>
      <div className="btn-row" style={{ marginTop: 8, flexWrap: "wrap", alignItems: "center" }}>
        <button className="btn" disabled={busy !== null}
          onClick={() => run("sample", async () => {
            const tool = await import("../lib/c2pa/tool");
            setSigned(tool.signFile(await tool.samplePng(), "sample.png", dst));
          })}>
          Sign a sample image drawn in this tab
        </button>
        <label className="small" htmlFor="c2pa-own">or a file of yours</label>
        <input id="c2pa-own" type="file" onChange={(e) => setOwn(e.target.files?.[0] ?? null)} />
        <button className="btn ghost" disabled={!own || busy !== null} onClick={async () => own && sign(await bytesOf(own), own.name)}>Sign your file</button>
      </div>
      {error && <p className="small" role="alert"><strong>Not done:</strong> {error}</p>}
      {signed && (
        <div style={{ marginTop: 10 }}>
          <table className="facts-table small">
            <tbody>
              <tr><th scope="row">manifest</th><td className="mono" style={{ overflowWrap: "anywhere" }}>{signed.manifestLabel}</td></tr>
              <tr><th scope="row">where it is</th><td>{signed.kind}, {signed.store.length.toLocaleString("en-US")} bytes</td></tr>
              <tr><th scope="row">time in this tab</th><td>{Math.round(signed.ms)} ms (key, certificate, manifest, signature and the check below)</td></tr>
            </tbody>
          </table>
          <Verdict v={signed.validation} />
          <Codes v={signed.validation} />
          <div className="btn-row" style={{ marginTop: 8 }}>
            <button className="btn ghost" onClick={() => downloadBlob(new Blob([signed.output.slice()], { type: signed.kind.includes("PNG") ? "image/png" : signed.kind.includes("JPEG") ? "image/jpeg" : signed.kind.includes("text") ? "text/plain;charset=utf-8" : "application/c2pa" }), signed.outputName)}>
              ⬇ {signed.outputName}
            </button>
          </div>
        </div>
      )}

      <h4 style={{ marginTop: 16 }}>Check a file</h4>
      <p className="small">A PNG, a JPEG or a text with its manifest inside, or any file with its .c2pa beside it. The check is the one above: the claim&apos;s
        assertions, the claim signature, the signer certificate against C2PA&apos;s profile and its dates, and the data hash over the
        file, with the status codes section 15 names. It reads only ML-DSA claim signatures.</p>
      <div className="btn-row" style={{ flexWrap: "wrap", alignItems: "center" }}>
        <label className="small" htmlFor="c2pa-check">File</label>
        <input id="c2pa-check" type="file" onChange={(e) => setToCheck(e.target.files?.[0] ?? null)} />
        <label className="small" htmlFor="c2pa-sidecar">its .c2pa, if it has one</label>
        <input id="c2pa-sidecar" type="file" accept=".c2pa" onChange={(e) => setSidecar(e.target.files?.[0] ?? null)} />
        <button className="btn ghost" disabled={!toCheck || busy !== null}
          onClick={() => toCheck && run("check", async () => {
            const tool = await import("../lib/c2pa/tool");
            setChecked(tool.checkFile(await bytesOf(toCheck), sidecar ? await bytesOf(sidecar) : null));
          })}>
          Check it
        </button>
      </div>
      {checked && (
        <div style={{ marginTop: 8 }}>
          {checked.problem && <p className="small"><strong>Not checked:</strong> {checked.problem}.</p>}
          {checked.validation && <><p className="small" style={{ marginBottom: 0 }}>Read from {checked.where}.</p><Verdict v={checked.validation} /><Codes v={checked.validation} /></>}
        </div>
      )}

      <h4 style={{ marginTop: 16 }}>The layers against the RFCs&apos; own examples</h4>
      <p className="small">The COSE signature against RFC 9964 Appendix A.2 (ML-DSA-44, -65 and -87 from the all-zero seed, each
        signature re-made byte for byte) and the certificate against RFC 9881 Appendix C (each self-signed certificate verified and
        its signed part re-encoded byte for byte): the cases the build&apos;s gate runs, run here.</p>
      <button className="btn ghost" disabled={busy !== null}
        onClick={() => run("kat", async () => setKat((await import("../lib/c2pa/kat")).runC2paKnownAnswers()))}>
        Run the RFC examples
      </button>
      {kat && (
        <table className="facts-table small" style={{ marginTop: 8 }}>
          <tbody>
            <tr><th scope="row">result</th><td>{kat.passed}/{kat.total} cases {kat.passed === kat.total ? "match" : <strong style={{ color: "var(--danger)" }}>differ</strong>}</td></tr>
            {kat.sources.map((s) => (
              <tr key={s.url}><th scope="row">source</th><td><a href={s.url} target="_blank" rel="noreferrer">{s.url.replace(/^https:\/\/www\./, "")}</a>, read {s.retrieved}, SHA-256 <span className="mono" style={{ wordBreak: "break-all" }}>{s.sha256.slice(0, 16)}…</span></td></tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
