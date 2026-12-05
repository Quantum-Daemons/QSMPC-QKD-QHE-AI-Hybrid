// Unified benchmark results panel (Round 7). It is CONTROLLED: the per-use-case page's single "Run"
// drives the live E2E pipeline and the assembled benchmark is passed in via `result` — there is no
// separate "Run benchmark" button. The MPC-FHE row is the live run's real measured FHE-linear +
// MPC-non-linear split; the QSMPC-FHE row and the security posture are the comparison (the quantum-advantage score is retired).
// `compact` (telecom/satellite, no private inference) shows the security posture only.
import { useRef } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { downloadCSV, downloadJSON, downloadNodePNG } from "../lib/export";
import Details from "./Details";
import { ChartReadout, HINT_KEYBOARD, ReadoutTooltip } from "./ChartReadout";

const colorFor = (path: string) => (path === "QSMPC-FHE" ? "#b072ff" : "#4f9dff");
/** Bar fill: the same colour as `colorFor`, plus a hatch on QSMPC-FHE so the path is not encoded by
 *  colour alone (WCAG 2.2 SC 1.4.1, Level A). `suffix` picks the per-chart pattern id, because an SVG
 *  pattern is resolved per document and two charts sharing one id is a real rendering hazard. */
const fillFor = (path: string, suffix = "") =>
  (path === "QSMPC-FHE" ? `url(#hatch-qsmpc${suffix})` : colorFor(path));
const FHE_COLOR = "#4f9dff";   // linear → FHE (CKKS)
const MPC_COLOR = "#f5a623";   // non-linear → MPC (secret-sharing)

export default function BenchmarkPanel(
  { compact = false, result = null, clientComputeMs = null }:
  { compact?: boolean; result?: any; clientComputeMs?: number | null },
) {
  const chartRef = useRef<HTMLDivElement>(null);
  const rows: any[] = result?.results ?? [];
  const facts: any[] = result?.security_facts ?? [];
  const workload = result?.workload ?? "linear";

  // Bars are labelled by PATH, not by backend.
  //
  // `backend` is a descriptive sentence - "node-seal CKKS + Polytune 2PC (measured: real 4-channel
  // encrypted convolution, 16 rotations over 196 packed patches)" - and as a category label it is
  // unusable: the latency chart rendered three bars and exactly one readable axis label, the short
  // one, so two of the three bars could not be identified at all. `path` is short, distinct, and is
  // already the first column of the Detailed results table below, so the chart and the table now
  // name the same rows the same way. The backend still reaches the reader through that table.
  // The QSMPC-FHE row's ct/pt is NEVER rendered, whichever transport produced it. The browser row
  // carries null; the Python row still carries a byte ratio of a SIMULATED state vector (1.2769 at
  // 8 qubits) for API compatibility. Neither is comparable with the CKKS byte ratio beside it, and
  // rendering either recreates the comparison the retired overview card and score made.
  const ctpt = (r: any) => (r.path === "QSMPC-FHE" ? null : r.ciphertext_plaintext_ratio ?? null);
  const ratioData = rows.filter((r) => ctpt(r) != null)
    .map((r) => ({ name: r.path, ratio: ctpt(r), path: r.path }));
  const latData = rows.map((r) => ({ name: r.path, latency: r.latency_ms, path: r.path }));
  // The browser's MPC-FHE row points at the private-inference figure, which counts the agreement over every held-out row
  // the page encrypts (8,192 on finance); its bare dash read as "not measured" beside that figure (2026-12-04).
  // THE "accuracy" FIELD IS AGREEMENT, and the column says so. No browser row fills it (`accuracy:
  // null` on every row clientCompute.ts assembles). The full deployment's MPC-FHE row fills it in
  // `classical_mpc_fhe.run_hybrid` as `correct / n`, where `correct` counts
  // `decision_matches_plaintext` over `extra.samples` inputs - the run's own one input in a live
  // run - so it is how often the encrypted path decided as the plaintext model did, not accuracy
  // against labels. The projected tier copies the medium tier's.
  const agreement = (r: any): string | null => {
    if (r.accuracy == null) return null;
    const n = typeof r.extra?.samples === "number" ? r.extra.samples : null;
    if (n != null) return `${Math.round(r.accuracy * n)} of ${n}`;
    return r.projected ? `${r.accuracy} (medium tier's)` : String(r.accuracy);
  };
  // hybrid split — the MPC-FHE row carries the linear-FHE vs non-linear-MPC breakdown
  const split = rows.find((r) => r.fhe_linear_ms != null && r.mpc_nonlinear_ms != null);
  // In the browser (Polytune) only the argmax runs as MPC, and on finance the square runs under CKKS with the layers;
  // the bars said "non-linear → MPC" there (2026-12-04). The server's split keeps its names.
  const argmaxOnly = /Polytune/.test(split?.backend ?? "");
  // The model size says something only where one varies: the browser runs the default "medium" on every row since its
  // size selector went (Round 18), so its tag and column read "medium" with nothing to choose between (the medical
  // content review of 2026-12-05). The server's pipeline still takes a size, and a projected row is marked by it.
  const sizeMatters = rows.some((r) => r.projected || (r.model_size != null && r.model_size !== "medium"));
  const splitData = split
    ? [{ name: argmaxOnly ? "layers → FHE" : "linear → FHE", ms: split.fhe_linear_ms, kind: "fhe" },
       { name: argmaxOnly ? "argmax → MPC" : "non-linear → MPC", ms: split.mpc_nonlinear_ms, kind: "mpc" }]
    : [];

  return (
    <div className="card" style={{ marginTop: 16 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", flexWrap: "wrap", gap: 8 }}>
        <h3 style={{ marginTop: 0 }}>
          {compact ? "Security posture" : "Benchmark — MPC-FHE and QSMPC-FHE rows (from this run)"}
        </h3>
        <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
          {result?.live && <span className="tag" style={{ borderColor: "#b072ff", color: "#b072ff" }}>live run</span>}
          {rows.length > 0 && (
            <>
              <button className="btn ghost" onClick={() => downloadCSV(rows, `benchmark_${workload}.csv`)}>⬇ CSV</button>
              <button className="btn ghost" onClick={() => downloadJSON(result, `benchmark_${workload}.json`)}>⬇ JSON</button>
              <button className="btn ghost" onClick={() => chartRef.current && downloadNodePNG(chartRef.current, `benchmark_${workload}.png`)}>⬇ PNG</button>
            </>
          )}
        </div>
      </div>

      {/* No "accuracy" in this promise: every browser row carries `accuracy: null`, so the browser
          never fills one, and the full deployment's MPC-FHE figure is agreement with the plaintext
          decision, which the table below labels as such. */}
      {rows.length === 0 && (
        <p className="muted" style={{ margin: "8px 0 0" }}>
          Press <b>▶ Start</b> above - the benchmark fills in from that live run (computation time, the
          security posture facts{compact ? "" : " and the FHE-linear / MPC-non-linear split"}). One run,
          one result.
        </p>
      )}

      {/* THE QUANTUM-ADVANTAGE SCORE THAT STOOD HERE IS RETIRED AND NOT RENDERED (2026-10-23).
          It printed "N/10", a tier, and "Quantum path is ~6146x more communication-compact and 5794x
          faster; dominant advantage". Its inputs did not measure the same thing on the two sides: a
          CKKS byte ratio over a QOTP qubit ratio that omits the 2n-bit key, a real CKKS + MPC
          inference over an 8-qubit simulation of an untrained circuit (the ratio moved 5794x, 8163x,
          9610x across three runs), and a 1.5x multiplier for a security label the run does not
          achieve. Same retirement, same reason, as the 0-100 composite below. */}

      {rows.length > 0 && (() => {
        const q = rows.find((r: any) => r.path === "QSMPC-FHE");
        // A table of what each row is, instead of a 279-word paragraph; the retirement history moved
        // into a fold. "The Security posture table above" was wrong - the table renders below - and
        // "Press Run" named a button labelled Start (both fixed in Round 58).
        return (
          <div style={{ margin: "8px 0 0" }}>
            <table className="facts-table small">
              <thead><tr><th>Row</th><th>What ran</th><th>Measured</th><th>Not comparable</th></tr></thead>
              <tbody>
                <tr><td>MPC-FHE</td><td>on finance, medical and genomics: real CKKS (node-seal) + a garbled-circuit 2PC argmax between notional parties. Telecom's student takes its class by the same 2PC argmax inside its IDS stage, which times it there, and satellite runs a CKKS check of a student and no 2PC; neither flow has a private-inference stage, so the row is absent on both</td><td>latency, communication, ct/pt</td><td>ct/pt measures CKKS slot use</td></tr>
                <tr><td style={{ color: "#b072ff" }}>QSMPC-FHE</td><td>state-vector simulation of an untrained QOTP + Clifford+T circuit on random input - RY encoding, an X/Z pad, then rounds of H, a CNOT ring and T (<code>quantum_comparison</code> stage). The pad is never undone and nothing is trained, so it predicts nothing; it is not a QCNN</td>
                  {/* "counted from the circuit" is true of the BROWSER row and false of the Python one.
                      `qsh/qhe/qcnn.py` builds no T gates; its `t_count()` is a Solovay-Kitaev budget,
                      ceil(3*log2(1/eps)) per rotation times the parameter count, returning 630 at 8 qubits.
                      The browser path counts 56 from an actual gate list. One table, two meanings, and the
                      caption asserted the stronger one for both. */}
                  <td>latency;{q?.t_gate_count != null
                    ? ` ${q.t_gate_count} T-gates / ${q.qubits} qubits`
                      + (q.t_gate_count > 200 ? " (a Solovay-Kitaev BUDGET over the rotations, not a gate count)"
                                              : " are counted from the circuit")
                    : " T-gates are estimated"}</td>
                  <td>ct/pt is a dash: a quantum ciphertext has no size in bytes</td></tr>
                <tr><td>plaintext</td><td>the published model, unencrypted, where the use case publishes one (genomics does not, so the row is absent there)</td><td>latency</td><td>a different model and computation</td></tr>
              </tbody>
            </table>
            <ul className="key-points" style={{ margin: "6px 0 0", paddingLeft: 18, fontSize: 12.5 }}>
              <li>The QSMPC-FHE row is simulated, not quantum hardware; its gate count, width and latency are measurements, its secrecy is not.</li>
              <li>The security model in that row is the SCHEME's, not this run's: the one-time pad is perfectly hiding with uniform secret key bits, and this simulation draws them from a generator seeded with 7, so they can be reproduced and are not secret.</li>
              <li>The Security posture table below gives per-row facts, each traceable to FIPS 203/204 or to this run.</li>
            </ul>
            <Details summary="Why two scores that used to sit here were retired">
              <p>
                The <b>quantum-advantage</b> score divided quantities that are not the same on the two sides -
                a ciphertext byte ratio by a qubit ratio, and a real encrypted inference by a simulation of an
                untrained circuit - and classical FHE also reaches a rate arbitrarily close to 1 (Gentry and
                Halevi, TCC 2019: 1 - &epsilon; for any &epsilon; &gt; 0; Brakerski, Doettling, Garg and Malavolta,
                TCC 2019: 1 - o(1)), so the gap it reported was not a quantum advantage. A quantum ciphertext has no size in bytes:
                the one-time pad maps n qubits to n qubits plus a 2n-bit classical key.
              </p>
              <p>
                The 0-100 composite: 14 of the 17 weights behind its five components carried no stated
                rationale, it scored a zero-secure-key run 100/100, and the 68-vs-96 gap it displayed was mostly
                an artefact of which arguments two functions happened to pass.
              </p>
            </Details>
          </div>
        );
      })()}

      {rows.length > 0 && (
        <div ref={chartRef}>
          {!compact && (
            <div className="grid cols-2" style={{ marginTop: 14 }}>
              <div className="card">
                <h3>CKKS ciphertext / plaintext size, this configuration (log)</h3>
                {/* Only the CKKS row is plotted. Its ratio is ciphertext bytes / (inputs x 8 bytes), so it
                    measures SLOT UTILISATION: an N = 8192 ciphertext is about 12x against 4,096 packed values
                    with three data primes, 16x with four (A2), and about 1,500x against 33 (Cheon, Kim, Kim, Song,
                    ASIACRYPT 2017); a model that sends one ciphertext a feature counts them all. The
                    quantum row is left out because a quantum ciphertext has no byte size. */}
                <p className="muted" style={{ fontSize: 12, margin: "0 0 6px" }}>
                  Depends on how many of the 4,096 slots are used (about 12x to 16x when all are filled, with three
                  or four data primes). The quantum
                  row is not plotted: a quantum ciphertext has no size in bytes.
                </p>
                <ChartReadout hint={HINT_KEYBOARD}>
                  <ResponsiveContainer width="100%" height={220}>
                    <BarChart accessibilityLayer title="Ciphertext to plaintext size ratio, log scale"
                              data={ratioData}>
                      <CartesianGrid stroke="#243049" />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#97a3b6" }} />
                      <YAxis scale="log" domain={[0.5, "auto"]} tick={{ fontSize: 11, fill: "#97a3b6" }} allowDataOverflow />
                      <Tooltip content={<ReadoutTooltip />} />
                      {/* WCAG 2.2 SC 1.4.1 (Level A). `colorFor` encoded the ciphertext PATH by fill
                          alone, and no legend explains the per-bar colours (the latency chart's, which
                          named only its single series, was removed in Round 74). The x-axis `name`
                          mitigates but does not cure it, because `name` is the workload rather than the
                          path. QSMPC-FHE now carries a hatch as well as its colour. */}
                      <defs>
                        <pattern id="hatch-qsmpc" patternUnits="userSpaceOnUse" width="5" height="5"
                                 patternTransform="rotate(45)">
                          <rect width="5" height="5" fill="#b072ff" />
                          <line x1="0" y1="0" x2="0" y2="5" stroke="#e5d0ff" strokeWidth="1.6" />
                        </pattern>
                      </defs>
                      <Bar dataKey="ratio" name="ciphertext / plaintext" unit="x">{ratioData.map((d, i) => <Cell key={i} fill={fillFor(d.path)} />)}</Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </ChartReadout>
              </div>
              <div className="card">
                <h3>Latency per inference (ms)</h3>
                {/* Kept as per-row measurements and captioned, following the recorded decision to state
                    non-comparability rather than hide a measurement. The two bars time different work. */}
                <p className="muted" style={{ fontSize: 12, margin: "0 0 6px" }}>
                  Different computations, not a speed comparison: MPC-FHE runs a real CKKS and garbled-circuit
                  inference; QSMPC-FHE simulates an untrained QOTP + Clifford+T circuit (8 qubits by default) on
                  random input.
                </p>
                <ChartReadout hint={HINT_KEYBOARD}>
                  <ResponsiveContainer width="100%" height={220}>
                    <BarChart accessibilityLayer title="Latency per inference, milliseconds"
                              data={latData}>
                      <CartesianGrid stroke="#243049" />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#97a3b6" }} />
                      <YAxis tick={{ fontSize: 11, fill: "#97a3b6" }} />
                      <Tooltip content={<ReadoutTooltip />} />
                      {/* No legend, since Round 74. It named the single `latency` series, explained
                          nothing about the per-bar colours (the note below says so), and drew its swatch
                          in the default black because the bars are coloured per cell: 1.23:1 against the
                          card, an invisible key (WCAG 2.2 SC 1.4.11). The card title names the measure,
                          as on the ratio chart beside it, which never had one.
                          WCAG 2.2 SC 1.4.1 (Level A). `colorFor` encoded the ciphertext PATH by fill
                          alone. The x-axis `name` mitigates but does not cure it, because `name` is the
                          workload rather than the path. QSMPC-FHE now carries a hatch as well as its
                          colour. */}
                      <defs>
                        <pattern id="hatch-qsmpc-lat" patternUnits="userSpaceOnUse" width="5" height="5"
                                 patternTransform="rotate(45)">
                          <rect width="5" height="5" fill="#b072ff" />
                          <line x1="0" y1="0" x2="0" y2="5" stroke="#e5d0ff" strokeWidth="1.6" />
                        </pattern>
                      </defs>
                      <Bar dataKey="latency" name="latency" unit=" ms">{latData.map((d, i) => <Cell key={i} fill={fillFor(d.path, "-lat")} />)}</Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </ChartReadout>
              </div>
            </div>
          )}
          {!compact && split && (
            <div className="card" style={{ marginTop: 14, borderColor: MPC_COLOR }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", flexWrap: "wrap", gap: 8 }}>
                <h3 style={{ margin: 0 }}>Hybrid split - layers to FHE, argmax to MPC</h3>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <span className="tag">{(split.device || "cpu").toUpperCase()}</span>
                  {sizeMatters && <span className="tag">{split.model_size}</span>}
                  {split.projected && <span className="tag" style={{ borderColor: MPC_COLOR, color: MPC_COLOR }}>projected</span>}
                </div>
              </div>
              {split.model_arch && (
                <p style={{ fontSize: 12, margin: "4px 0 2px" }}>
                  Model: <b>{split.model_arch}</b>
                  {/* Not when the label already gives the count (the encrypted model's cost row does, for the results
                      table): "(14,978 params); ... · 14,978 params" read on the finance page (2026-12-04). en-US, as the
                      label is, so a German browser does not print "14.978". */}
                  {split.model_params != null && !split.model_arch.includes(`${split.model_params.toLocaleString("en-US")} params`)
                    ? <span className="muted"> · {split.model_params.toLocaleString("en-US")} params</span> : null}
                </p>
              )}
              <p className="muted" style={{ fontSize: 12, margin: "2px 0 10px" }}>
                The model&apos;s layers run under CKKS/FHE{split.device === "gpu" ? " (GPU)" : ""}: linear layers (matmul/conv),
                and on finance the square network&apos;s square as well, since 2026-11-25. On the
                server, ReLU and argmax run under MPyC secret sharing; in the browser this path sends only the argmax to
                a <code>Polytune</code> garbled-circuit 2PC, and the medical student&apos;s ReLU and pooling run in the
                clear in the client after each layer is decrypted (MPyC is pure Python and is not in the
                bundle). Cards of their own run ReLUs in garbled circuits too, on one held-out example each: finance&apos;s
                MLP and compact GNN under MPC, and the medical page&apos;s &quot;The CNN student under MPC&quot;. {split.backend}.
              </p>
              <div className="grid cols-2">
                <ChartReadout hint={HINT_KEYBOARD}>
                  <ResponsiveContainer width="100%" height={180}>
                    <BarChart accessibilityLayer title="Time split: linear layers under FHE against non-linear under MPC"
                              data={splitData}>
                      <CartesianGrid stroke="#243049" />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#97a3b6" }} />
                      <YAxis tick={{ fontSize: 11, fill: "#97a3b6" }} label={{ value: "ms", angle: -90, position: "insideLeft", fill: "#97a3b6", fontSize: 11 }} />
                      <Tooltip content={<ReadoutTooltip />} />
                      <Bar dataKey="ms" name="time" unit=" ms">{splitData.map((d, i) => <Cell key={i} fill={d.kind === "fhe" ? FHE_COLOR : MPC_COLOR} />)}</Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </ChartReadout>
                <div style={{ display: "flex", flexDirection: "column", justifyContent: "center", gap: 10 }}>
                  <div><span style={{ color: FHE_COLOR }}>■</span> FHE layers: <b>{split.fhe_linear_ms} ms</b>
                    {split.fhe_student_ms != null
                      ? <span className="small muted"> (the encrypted CNN student {split.fhe_student_ms} ms, the bundled Wisconsin
                          regression {Math.round((split.fhe_linear_ms - split.fhe_student_ms) * 100) / 100} ms)</span>
                      : null}</div>
                  <div><span style={{ color: MPC_COLOR }}>■</span> {argmaxOnly ? "MPC, the argmax" : "MPC-non-linear"}: <b>{split.mpc_nonlinear_ms} ms</b></div>
                  <div className="muted">MPC communication: <b>{split.mpc_comm_kb ?? "-"} KiB</b></div>
                  <div className="muted">total: <b>{split.latency_ms} ms</b>{split.fhe_student_ms != null
                    ? <> for both encrypted models and the regression&apos;s 2PC argmax, not one inference</> : <> / inference</>}</div>
                  {/* WHAT THIS NUMBER IS, because directly under "total: 707 ms" and labelled
                      "client compute (wall-clock)" it read as the whole computation costing 0.07 ms
                      in the browser. It times the `privateInference` call only - the PLAINTEXT
                      reference this page runs so it has something to compare the encrypted result
                      against - and a linear model over 8 features is genuinely sub-millisecond. */}
                  {clientComputeMs != null && (
                    <div className="muted">
                      {/* Not "plaintext reference" alone: the table's plaintext row is the PUBLISHED model in ONNX, a
                          different computation (34.79 ms against 0.07 ms on medical; the content review of 2026-12-05). */}
                      the encrypted step&apos;s plaintext reference (the bundled model, unencrypted): <b>{clientComputeMs} ms</b>{" "}
                      <span className="small">— the unencrypted comparison run, not the total above{rows.some((r) => r.path === "plaintext")
                        ? <>, and not the table&apos;s plaintext row, which is the published model</> : null}</span>
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
          {facts.length > 0 && (
            <div className="card" style={{ marginTop: 14 }}>
              {/* "what this run measured" headed rows that come from an analytic channel model: no
                  QKD device exists in this project, so the QKD rows are now labelled "simulated". */}
              <h3>Security posture — what this run measured or simulated</h3>
              <p className="muted small" style={{ marginTop: 0 }}>
                Reported, not scored. Each row is checkable against a published standard, measured in
                this run, or simulated by this run's analytic quantum-channel model (every QKD row - no
                QKD device exists here), and says which. There is no composite: the 0-100 score this
                replaced summed five components built from weights that were chosen rather than derived,
                and it awarded a perfect 100 to a run whose quantum channel produced zero secure key bits.
              </p>
              <table className="mini-table">
                <tbody>
                  {facts.map((f) => (
                    <tr key={f.label} className={f.warn ? undefined : "metric-companion"}>
                      <th scope="row">{f.label}</th>
                      <td className="num">{f.value}</td>
                      <td className="muted small">
                        {f.kind === "standard" ? "standard · " : f.kind === "simulated" ? "simulated · " : "measured · "}{f.source}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {facts.filter((f) => f.warn).map((f) => (
                <div key={f.label} className="note" style={{ marginTop: 10, borderColor: "var(--warn)", color: "var(--warn)" }}>
                  ⚠ <b>{f.label}:</b> {f.warn}
                </div>
              ))}
            </div>
          )}
          {!compact && (
            <div className="card" style={{ marginTop: 14 }}>
              <h3>Detailed results</h3>
              {/* Narrower cells (Round 80): in DejaVu Sans the eleven columns were 5 px wider than the
                  card at 1280 px, which scrolled sideways for them. Narrower windows scroll it by design. */}
              <table style={{ ["--cell-pad-x" as string]: "6px" }}>
                {/* The last column was headed "model" and rendered `security_model`, so the table
                    had no model column at all while appearing to have one. Both are shown now, and
                    the model one matters here: these rows are not all the same model. */}
                <thead><tr><th>path</th><th>model</th><th>backend</th>{sizeMatters && <th>size</th>}<th>latency ms</th><th>FHE-lin ms</th><th>MPC-nl ms</th><th>comm KiB</th><th>matches plaintext</th><th>ct/pt</th><th>security model</th></tr></thead>
                <tbody>
                  {rows.map((r, i) => (
                    <tr key={i}>
                      <td style={{ color: colorFor(r.path) }}>{r.path}</td>
                      <td style={{ fontSize: 12 }}>{r.model_arch ?? "—"}</td>
                      <td>{r.backend}</td>
                      {sizeMatters && <td>{r.model_size ?? "—"}{r.projected ? "*" : ""}</td>}
                      <td>{r.latency_ms}</td>
                      <td style={{ color: FHE_COLOR }}>{r.fhe_linear_ms ?? "—"}</td>
                      <td style={{ color: MPC_COLOR }}>{r.mpc_nonlinear_ms ?? "—"}</td>
                      <td>{r.mpc_comm_kb ?? "—"}</td>
                      <td>{agreement(r) ?? (r.path === "MPC-FHE" && /Polytune/.test(r.backend ?? "")
                        ? "in the private-inference figure" : "—")}</td><td>{ctpt(r) ?? "—"}</td>
                      <td style={{ fontSize: 12 }}>{r.security_model}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {rows.some((r) => r.projected) && (
                <p className="muted" style={{ fontSize: 12, margin: "6px 0 0" }}>
                  * large tier is projected from measured medium-tier per-op cost (MACs / comparison counts), not run end-to-end.
                </p>
              )}
              {rows.some((r) => agreement(r) != null) && (
                <p className="muted" style={{ fontSize: 12, margin: "6px 0 0" }}>
                  &quot;matches plaintext&quot; counts the inputs on which the encrypted path reached the same
                  decision as the plaintext model; it is agreement, not accuracy against true labels.
                </p>
              )}
              {rows.some((r) => r.path === "plaintext") && (
                <p className="muted" style={{ fontSize: 12, margin: "6px 0 0" }}>
                  The plaintext row is a reference point, not a denominator. It is a different model
                  from the encrypted rows - the published Hugging Face model on its own corpus, against
                  the model the page&apos;s FHE path evaluates (finance&apos;s square network, medical&apos;s CNN
                  student, a linear model elsewhere) - so dividing one latency by the other does not give an FHE overhead. Compare
                  the model column before comparing the times.
                </p>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
