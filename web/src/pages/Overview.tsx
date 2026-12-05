import { Link } from "react-router";

import ArchitectureDiagram from "../components/ArchitectureDiagram";
import Details from "../components/Details";
import StageBadge from "../components/StageBadge";
import { DEMO_BANNER, isClientDemo } from "../lib/demoMode";

export default function Overview() {
  // THE CIPHERTEXT-RATIO CARD THAT STOOD IN THIS ROW IS REMOVED, AND NOTHING REPLACES IT.
  //
  // It read "~1.32 Rate-1 QFHE ciphertext/plaintext ratio vs ~1483x for classical CKKS", from two
  // configuration constants, and it compared things that are not the same quantity:
  //
  //   1.32  was (bytes of a CLASSICALLY SIMULATED 2^n-amplitude state vector + a KEM-wrapped pad) /
  //         (bytes of that state vector). A quantum ciphertext has no size in bytes; the exponential
  //         denominator is a property of the simulation, and the code itself measures 1.2769 at 8
  //         qubits. The number is NOT in the Rate-1 QFHE paper it was attributed to
  //         (Chardouvelis, Doettling, Malavolta, TCC 2021, ePrint 2020/1454), which reports no
  //         concrete figure: its "rate 1" is an asymptotic limit for long messages, under quantum LWE.
  //   1483  was CKKS ciphertext bytes / (about 34 float64 inputs) - slot UTILISATION. The same
  //         N = 8192 ciphertext is ~12x against 4,096 packed values (Cheon, Kim, Kim, Song,
  //         ASIACRYPT 2017).
  //
  // And classical FHE reaches rate 1 too (Gentry-Halevi, TCC 2019; Brakerski-Doettling-Garg-Malavolta,
  // TCC 2019) - rate-1 QFHE is built on the latter - so a gap between these two numbers is not a
  // quantum advantage. A user's independent check flagged the card on 2026-10-06; it was removed on
  // 2026-10-23. `tests/test_the_retired_comparisons_stay_retired.py` keeps it from coming back.

  return (
    <div>
      {/* The banner states the two facts that make this project unusual - real CKKS and real
          garbled-circuit MPC execute in the visitor's own tab, and no computation reaches a server -
          and it rendered on every page EXCEPT the one visitors land on. */}
      {isClientDemo() && <div className="note" style={{ marginBottom: 14 }}>{DEMO_BANNER}</div>}
      <h1 className="page-title">Quantum-Safe Hybrid Orchestration</h1>
      <p className="page-sub">
        {/* Was "chains QKD -> QSMPC -> QHE/FHE -> privacy-preserving AI", which this page's own
            diagram contradicts: in this build nothing the QKD stage produces reaches the session
            key, the multi-party steps are classical, and the QHE circuit is "neither MPC nor a
            homomorphic evaluation" (WS4 below). The chain is now the one a run executes. */}
        An end-to-end security layer on a <b>PQC-first hybrid</b> foundation: an ML-KEM-768 + X25519
        session key, then <b>multi-party computation</b>, <b className="hl-q">CKKS homomorphic
        encryption</b> and <b>privacy-preserving inference</b>, with a simulated{" "}
        <b className="hl-c">QKD</b> link beside them.{" "}
        {isClientDemo()
          ? "In this browser demo the session key comes from the PQC handshake alone, and the QKD stage reports a key length only."
          : "This deployment folds simulated QKD bits into the session key."}{" "}
        {/* Was "validated for finance, healthcare, genomics and telecom/defence". Nothing here is
            validated in any of those settings - the Research PoC note on this page says the
            quantum-channel results are "simulated, not hardware-validated" - and the list left out
            the fifth use case; the sixth, DeFi lending, came in Round 86. */}
        Demonstrated on finance, healthcare, genomics, telecom / defense, satellite and DeFi lending use cases.
      </p>

      <div className="grid cols-4">
        <div className="card"><div className="kpi c">4</div><p>workstreams: AI-QKD, QML-IDS, QSMPC×QKD, QHE×AI</p></div>
        {/* QUALIFIED, because the unqualified card claimed more than any run here achieves. The
            quantum one-time pad is information-theoretically hiding AS A SCHEME, given a uniform
            secret pad (Ambainis, Mosca, Tapp, de Wolf, FOCS 2000). In this demo the pad is drawn from
            a seeded, non-cryptographic generator, and on the Python path it is wrapped by
            ML-KEM-768 + X25519, which makes the composite computational (MLWE, FIPS 203). */}
        <div className="card"><div className="kpi q">2</div><p>security models compared: computational (RLWE, MLWE) vs information-theoretic <i>as a scheme</i> (quantum one-time pad). This demo seeds the pad, so no run here is information-theoretically secure.</p></div>
        {/* Both are a TARGET and a TIMELINE, not commitments. Cloudflare (blog "Cloudflare targets 2029 for full
            post-quantum security", 2026-04-07): "We now target 2029 to be fully post-quantum (PQ)
            secure including, crucially, post-quantum authentication", with intermediate milestones
            "subject to change". Google (2026-03-25): "We're setting a timeline for post-quantum
            cryptography migration to 2029". CNSA 2.0 binds national security systems only, and what
            CNSSP 15 requires from 2027 is CNSA 2.0 algorithms in new acquisitions (NSA CNSA 2.0 FAQ
            Ver. 2.2, Oct 2026) - "quantum-resistant" was looser than the rule. */}
        <div className="card"><div className="kpi c">2029</div><p>Cloudflare target for full PQC including authentication; Google has set 2029 as its PQC migration timeline. For national security systems, CNSA 2.0 algorithms are required in new acquisitions from 2027</p></div>
        {/* The novelty, stated where a first-time visitor reads it. Everything else on this page is
            context that other projects share; this is the part that is unusual, and it was legible
            only from the banner - which did not render here.
            BUILD-DEPENDENT, like the banner above: "0 server-side compute in this demo" is a fact of
            the client-only build the public demo ships. A full deployment sends every run to its
            server (POST /api/run in `api.ts`), and this card said 0 there too. */}
        {isClientDemo()
          ? <div className="card"><div className="kpi c">0</div><p><b>server-side compute</b> in this
            demo: CKKS, garbled-circuit MPC and the model inference all run in your tab - the two MPC
            parties are notional, both in this one tab. See{" "}
            <Link to="/value">what is and is not new</Link>.</p></div>
          : <div className="card"><div className="kpi c">0</div><p><b>server-side compute</b> in the
            client-only build the public demo ships, where CKKS, garbled-circuit MPC and the model
            inference run in the visitor&apos;s tab. This full deployment is not that build: its runs go
            to its server, where TenSEAL or OpenFHE (CKKS) and MPyC (secret sharing) compute. Add{" "}
            <code>?demo=client</code> to the address to run the browser path here. See{" "}
            <Link to="/value">what is and is not new</Link>.</p></div>}
      </div>

      {/* Moved up from the bottom of the page in Round 58: the limits of what a visitor is about to read
          belong before it, not after the architecture and workstreams. Text unchanged. */}
      <div className="note" style={{ marginTop: 16 }}>
        {/* This note used to say QKD was an add-on "per BSI" and that "the hybrid framing here is
            BSI's". BSI's hybrid (TR-02102-1 v2026-01 section 2.2) is PQC + CLASSICAL key agreement and
            does not mention QKD; section 2.1 does not recommend QKD at all. So the QKD add-on is this
            project's choice alone.
            Nor does the layer "implement what BSI recommends", which this note said until Round 84.
            Read at bsi.bund.de on 2026-10-31: TR-02102-1 v2026-01 (2026-01-23) recommends ML-KEM-768
            and ML-KEM-1024 (Table 2.7) and, for elliptic curves, the four Brainpool curves (Table B.3);
            "25519" appears nowhere in it. TR-02102-2 v2026-01 (TLS, 2026-01-27) leaves x25519 out of
            its TLS 1.3 groups (Table 10: secp256r1/384r1/521r1, brainpool*tls13, ffdhe3072/4096). Its
            section 3.4.2 waited on the RFC for the TLS hybrids, which came as RFC 10024 in August 2026;
            BSI's TR-02102 page, read 2026-11-08 and again 2026-11-23 (it shows no update date), now gives the position used below. So the hybrid has BSI's shape and its ML-KEM half is
            BSI-recommended; its X25519 half is not. */}
        <b>Research PoC.</b> Quantum-channel results (QKD distance and QBER, QSDC) are <b>simulated</b>,
        not hardware-validated; photonic inference and full qOLE are not implemented here. QKD appears only as an optional add-on
        to the PQC hybrid, never standalone, and that is this project's choice, not a recommendation:{" "}
        <b>BSI TR-02102-1 v2026-01</b> states that QKD "is currently not ready for use from a security
        point of view" and does not recommend it (section 2.1). What BSI recommends is hybrid key
        agreement combining a quantum-safe and a classical mechanism (section 2.2). The ML-KEM + X25519
        layer has that shape, and only its ML-KEM half is a BSI-recommended mechanism (Table 2.7):
        X25519 is neither among BSI&apos;s recommended curves (the Brainpool curves, Table B.3) nor
        among its recommended TLS 1.3 groups (TR-02102-2 v2026-01, Table 10). For TLS, BSI&apos;s
        TR-02102 page (read 2026-11-08, again 2026-11-23) says that, now RFC 10024 has specified them, SecP256r1MLKEM768 and SecP384r1MLKEM1024 will be
        recommended in the next TR-02102-2 and can already be used TR-compliant in TLS 1.3, and that
        X25519MLKEM768 can also be used. NSA
        answers "No" to using QKD to protect a national security system.
      </div>

      <h2 style={{ marginTop: 32 }}>Architecture at a glance</h2>
      {/* Replaces a row of text pills. They drew "QRNG entropy" as its own stage (it runs inside the
          PQC handshake), coloured the CKKS stage with the warning style used for scaffolds (CKKS is
          real), and put QKD on the key path, where nothing it produces goes in the browser. */}
      <div className="card"><ArchitectureDiagram /></div>

      <h2 style={{ marginTop: 32 }}>The four workstreams</h2>
      <div className="card">
        <table className="facts-table small">
          <thead><tr><th>Workstream</th><th>What it covers</th><th>In this demo</th></tr></thead>
          <tbody>
            <tr><td>WS1 · AI-QKD</td>
              <td>BB84 decoy-state (two intensities on fibre; signal, weak decoy and vacuum on the satellite link) and E91/CHSH key agreement; OptiQKD tunes decoy and basis parameters; a QRNG with SP 800-90B health tests</td>
              <td><StageBadge kind="simulated" /> channel; the optimiser and the health tests really run. The optimiser is named after v1 of the paper it follows; that paper&apos;s v2, retitled AML-QKD, reports +14–25% in simulation (arXiv:2603.04192v2)</td></tr>
            <tr><td>WS2 · QML-IDS</td>
              <td>Seven QKD attack types plus normal traffic - eight classes; classical RF baseline against a PennyLane variational quantum classifier</td>
              <td>Synthetic telemetry. The page runs a softmax and the published random forest (telecom_ids.qml); the quantum-kernel SVC and the QNN are offline figures, not run here, and the SVC&apos;s fidelity kernel equals a classical product kernel</td></tr>
            <tr><td>WS3 · QSMPC × QKD</td>
              <td>Shamir + d-level QFT secure summation and private set intersection over the PQC channel; a quantum oblivious transfer sketch is in the repository and in no flow</td>
              <td><StageBadge kind="notional" /> classical PSI and additive-share secure sum, all parties in this tab. The PSI runs RFC 9497&apos;s OPRF over ristretto255: Bank A learns the shared accounts and the size of Bank B&apos;s list, Bank B only the size of Bank A&apos;s. It is semi-honest and not post-quantum, and its messages are sealed under the PQC session key. The QFT form runs in the full deployment, simulated</td></tr>
            {/* "Rate-1 QFHE transport" named a scheme the code does not run: Rate-1 QFHE
                (Chardouvelis, Doettling, Malavolta, TCC 2021) is homomorphic, and
                `qhe/rate1_qfhe.py` has no Eval - it pads a state and sends the pad under the hybrid
                KEM. The comparison stage goes by ONE name, the one the benchmark row, the run log,
                the use-case page and the orchestration graph use: the QSMPC-FHE comparison. */}
            <tr><td>WS4 · QHE × AI</td>
              <td>Quantum one-time pad, a QCNN classifier, a QOTP sent with its pad under a KEM (transport only, not a homomorphic scheme); classical CKKS for comparison</td>
              <td><StageBadge kind="real" /> node-seal CKKS; the QSMPC-FHE comparison, an untrained QOTP + Clifford+T circuit <StageBadge kind="seeded" /> that predicts nothing and, with one party and a pad that is never updated or removed, is neither MPC nor a homomorphic evaluation; on finance, medical and telecom an optional trained QCNN, run unencrypted or with its input under CKKS, where its readout is a linear form the server evaluates (classical computation under RLWE, not quantum homomorphic encryption); on satellite two trained QCNNs whose tree networks run under CKKS in their card, and on DeFi one re-scored in the clear. The QSMPC-FHE comparison and the unencrypted QCNN are not private inferences. TenSEAL / OpenFHE in the full deployment, or HEonGPU on a machine with an NVIDIA GPU where it is built</td></tr>
          </tbody>
        </table>
        <Details summary="The four workstreams in full">
          <div className="grid cols-2">
          <div className="card">
            <h3>WS1 · AI-QKD — parameter optimization + entropy</h3>
            {/* arXiv:2603.04192 v1 (OptiQKD) reported a median SKR gain of +20-30%; v2 (AML-QKD,
                2026-06) revised that down to +14-25%. Quoting ">20%" targets a figure the authors
                themselves superseded. Both versions are simulation-only. */}
            {/* "a 2026 survey reports +15-20% for deep-RL controllers" read as the survey's finding.
                The survey measures nothing; section V-B and section VII-A3 relay ONE study's figure,
                Shingne et al.'s DRL+VAE controller under noisy conditions (read 2026-11-06). */}
            <p>BB84 <b>decoy-state</b> (two intensities on fibre; signal, weak decoy and vacuum on the satellite link, after Micius) (+ a selectable <b>E91/CHSH</b> protocol) with QBER/SKR telemetry; <b>OptiQKD</b>, this project&apos;s optimiser (gradient-free coordinate ascent, over the analytic decoy-state model in this browser and over a scikit-learn surrogate in the full deployment), searches the decoy and basis parameters for a higher asymptotic secret-key rate, with a convergence metric; in this browser what it finds is reported and not applied to the run&apos;s key, which takes the bases at even odds. It is named after v1 of the paper it follows; v2, retitled AML-QKD, forecasts with a temporal convolutional network and tunes with a PPO agent, and reports a median gain of +14–25% over static operation in simulation (arXiv:2603.04192v2). A 2026 survey (arXiv:2608.08280) relays one study&apos;s +15–20% for a deep-RL controller under noisy conditions (Shingne et al.). A run here reports its gain over this demo's default parameters, which is not comparable with either. A <b>QRNG</b> entropy source (state-vector measurement + SP 800-90B min-entropy and section 4.4 health tests + Leftover-Hash-Lemma extractor) is <b>measured and reported alongside</b> the key material. Eavesdropper detection via QBER inflation.</p>
          </div>
          <div className="card">
            <h3>WS2 · QML-IDS — intrusion detection</h3>
            {/* The dataset is 8 classes = 7 attack types + normal traffic, per Al-Kuwari et al.
                (IET Quantum Communication 7(1), e70028, 2026). "Eight attack scenarios" miscounts it. */}
            <p>Seven QKD attack types plus normal traffic - eight classes in total (intercept-resend, PNS, Trojan, detector blinding and others). Classical RF baseline + PennyLane variational quantum classifier, shown as an architecture comparison rather than a performance claim. The browser runs a softmax and the published random forest; the quantum-kernel SVC and the QNN figures come from the full deployment's offline training, and the SVC&apos;s fidelity kernel equals the classical product kernel prod cos^2.</p>
          </div>
          <div className="card">
            <h3>WS3 · QSMPC × QKD</h3>
            {/* "quantum oblivious transfer" listed a protocol this project does not have: qot.py says
                "It is not a secure OT" and "Nothing is built on it", and the table above already calls
                it a sketch in no flow. */}
            <p>Shamir + d-level QFT secure summation (faithful to the paper example), a quantum oblivious transfer sketch (not a secure OT, and no flow uses it), and a private set intersection on RFC 9497&apos;s OPRF whose messages are sealed under the PQC session key. The OPRF&apos;s security rests on the One-More Gap Computational Diffie-Hellman assumption (RFC 9497, section 7.2.1), which falls to a quantum computer that solves discrete logarithms, so the PSI is not post-quantum.</p>
          </div>
          <div className="card">
            <h3>WS4 · QHE × AI</h3>
            <p>Quantum one-time pad (perfectly hiding as a scheme; the demo applies the mask with a seeded key, so its structure and cost are measured and its secrecy is not). Two kinds of circuit: the QSMPC-FHE comparison, an untrained QOTP + Clifford+T circuit whose pad is never undone, so its output follows the key rather than the input and it is not a private inference; and trained QCNN classifiers. On finance, medical and telecom one runs unencrypted unless the visitor selects it under CKKS, where its input is encrypted and its readout evaluated as a linear form over the encoding&apos;s Pauli products; on satellite two run with their tree networks under CKKS in their card, and on DeFi one is re-scored in the clear. The trained circuit is a tree of two-qubit blocks on disjoint pairs for finance, medical, satellite and DeFi, and Hur, Kim and Park's two-qubit block on every neighbouring pair for telecom, on 7 or 8 qubits. It is simulated exactly, as any circuit of that width can be, and Bermejo et al. (PRX Quantum 7, 020304, 2026) show that QCNNs taking classical data through a product embedding, as these do, can be simulated classically with no quantum device at all. At the shipped seed logistic regression beats it on telecom and ties it on medical, and over five seeds leads on medical by 0.0186. On finance the shipped circuit leads logistic regression on the same inputs (minority-class F1 0.5095 against 0.4968), but it is the validation pick of twenty seeds, over which its test average precision, 0.253, is below that regression&apos;s 0.370. The Python package also sends a QOTP-padded state with its pad under the hybrid KEM; that is transport only, with no homomorphic evaluation, so it is not the Rate-1 QFHE scheme (Chardouvelis, Doettling and Malavolta, TCC 2021) its module is named after. Classical CKKS (TenSEAL CPU / OpenFHE CPU, or HEonGPU on a GPU where it is built) for comparison.</p>
          </div>
        </div>
        </Details>
      </div>

      <h2 style={{ marginTop: 32 }}>Crypto-agility: what can be swapped</h2>
      {/* Was one paragraph listing the PQC+QKD combiner as a run option. No run control selects it:
          it is a setting of the agent panel's MCP channel, and the browser pipeline mixes no QKD key
          at all. And TenSEAL / OpenFHE are full-deployment selectors - the demo's FHE is fixed. */}
      <div className="card">
        <table className="facts-table small">
          <thead><tr><th>Family</th><th>Options</th><th>Where it is selected</th></tr></thead>
          <tbody>
            <tr><td>KEM</td><td>ML-KEM-768 + X25519; ML-KEM-1024 + X25519</td><td>run controls, every run page</td></tr>
            <tr><td>Signature</td><td>ML-DSA-65; ML-DSA-87</td><td>run controls</td></tr>
            <tr><td>Quantum channel (the key source in the full deployment)</td><td>On: a simulated QKD stage, which in the browser adds no key material (it yields a key length; the session key comes from the PQC handshake alone), and in the full deployment folds 256 or more simulated bits into the key; off: PQC only</td><td>run controls</td></tr>
            <tr><td>QKD protocol</td><td>BB84 decoy-state; E91/CHSH - both simulated</td><td>Parameters panel</td></tr>
            <tr><td>QRNG extractor</td><td>von Neumann; Toeplitz (LHL); seedless two-source</td><td>Parameters panel</td></tr>
            <tr><td>PQC+QKD combiner</td><td>HKDF (dual-PRF); a Toeplitz + QLHL extractor seeded with SHAKE-256 of its own inputs, so computational, not information-theoretic (the QLHL needs a seed independent of the input; Giestinhas and Spiller, arXiv:2603.26907). In the browser the QKD input is a fixed 32-byte constant</td><td>the agent panel's MCP channel on the use-case pages; browser pipeline runs mix no QKD key</td></tr>
            <tr><td>FHE / MPC backend</td><td>browser: node-seal CKKS, Lattigo&apos;s threshold CKKS and BGV (the federated aggregation, and DeFi&apos;s committee, which its custody setting chooses), and garbled-circuit 2PC; full deployment: TenSEAL or OpenFHE, or HEonGPU on a machine with an NVIDIA GPU where it is built, with MPyC for the non-linear layers, the one MPC backend this deployment runs</td><td>run controls in the full deployment only</td></tr>
          </tbody>
        </table>
        <p>Selection is operator-driven; there is no in-band cipher-suite negotiation. Open the{" "}
          {/* A raw <a> here triggered a full page reload out of the SPA. */}
          <Link to="/orchestration">E2E Orchestration</Link> page to run it live.</p>
      </div>
    </div>
  );
}
