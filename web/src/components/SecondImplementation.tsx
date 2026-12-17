// Round 86, batch 46 (PQ24). See src/lib/webcryptoSecondImpl.ts for what can and cannot be compared between the two
// implementations, and why key generation is checked by its effect rather than by comparing public keys.
import { useState } from "react";
import { secondImplementationDemo, type SecondImplementationResult } from "../lib/webcryptoSecondImpl";

export default function SecondImplementation() {
  const [run, setRun] = useState<SecondImplementationResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);

  const go = async () => {
    setBusy(true);
    setFailure(null);
    try {
      setRun(await secondImplementationDemo());
    } catch (e) {
      setFailure(String((e as Error)?.message ?? e));
    } finally {
      setBusy(false);
    }
  };

  const offeredResults = run?.results.filter((r) => r.offered) ?? [];
  const total = offeredResults.reduce((n, r) => n + r.checks.length, 0);
  const failed = offeredResults.reduce((n, r) => n + r.checks.filter((c) => !c.pass).length, 0);

  return (
    <div className="card">
      <h3>The same seeds through this browser's own ML-DSA and ML-KEM</h3>
      <p>
        This project signs with one library, <code>@noble/post-quantum</code>. The NIST vectors above check it against
        the standard, so a mistake it makes alone would still pass them. Chrome 155 and later carry ML-DSA and ML-KEM
        in WebCrypto, written by other people in another language: this puts the same seeds through both and reports
        whether they agree. It compares two implementations; it does not validate or certify either.
      </p>
      <button className="btn" onClick={go} disabled={busy}>
        {busy ? "Running…" : "Compare implementations"}
      </button>
      {failure && <p style={{ color: "var(--danger)" }}>{failure}</p>}

      {run && (
        <>
          {!run.subtle && (
            <p style={{ marginTop: 12 }}>
              This page has no <code>crypto.subtle</code>
              {run.secureContext ? "" : ", because it is not running in a secure context"}, so there is nothing to
              compare against here.
            </p>
          )}
          {run.results.map((r) => (
            <div key={r.algorithm} style={{ marginTop: 14 }}>
              <b>{r.algorithm}</b>
              {!r.offered ? (
                <p style={{ marginTop: 4 }}>
                  This browser does not offer it in WebCrypto{r.reason ? ` (${r.reason})` : ""}. Firefox and Safari do
                  not carry these algorithms yet; Chrome 155 and later do. Nothing is wrong with either implementation
                  — there is simply no second one here to compare against.
                </p>
              ) : (
                <table style={{ marginTop: 6 }}>
                  <tbody>
                    {r.checks.map((c) => (
                      <tr key={c.what}>
                        {/* The comparison names the row, as the other result tables on this page do, so a screen
                            reader reads "true" against what was compared rather than on its own. */}
                        <th scope="row" style={{ fontWeight: "normal" }}>{c.what}</th>
                        <td style={{ color: c.pass ? "var(--accent-2)" : "var(--danger)" }}>{String(c.pass)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          ))}
          {total > 0 && (
            <p style={{ marginTop: 12 }}>
              {failed === 0
                ? `${total} comparisons, all in agreement, in ${run.elapsedMs} ms.`
                : `${failed} of ${total} comparisons disagree.`}{" "}
              Signatures and ciphertexts are never compared byte for byte: both are randomised, so the check is that
              each side accepts what the other produced, and refuses it once a byte is changed. A damaged ML-KEM
              ciphertext is expected to yield a different shared secret rather than an error, which is how FIPS 203
              rejects.
            </p>
          )}
        </>
      )}
    </div>
  );
}
