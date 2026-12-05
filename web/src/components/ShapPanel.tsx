// Signed SHAP feature-attribution chart for a use case's private-inference decision.
// Reads the run's `explanation` artifact (exact linear SHAP, ML-DSA-signed). What EU AI Act Art. 13
// would ask of THIS use case comes from `aiActScope.ts`: until Round 69 the panel printed "Art. 13,
// applicable 2 Dec 2027" on every page, which was right for none of them - two use cases are not
// high-risk at all, and the two that are reach it through Annex I, from 2 August 2028.
// `surfacedBackend` is the backend the run actually used - `artifacts.primary_inference.backend`,
// one of "qcnn-trained" or "ckks". It is deliberately NOT the `inference` control's value: selecting
// QCNN on a use case that ships no trained weights falls back to CKKS, and gating this panel on the
// control made it assert that a quantum circuit produced a class that CKKS produced.
// `isOfReportedClass` says whether the explained model is the one that produced the class this page
// reports. It is true where the page's class comes from that model (telecom and satellite have no
// `private_inference` stage; on the others it holds only when CKKS evaluated the explained model), and false otherwise. The paragraph below used to assert the false case
// unconditionally - so on the two pages where the attribution is of the reported decision, the panel
// told the reader not to read it that way. It survived because the error points toward caution and so
// reads as rigour. `clientCompute` sets the flag explicitly at each explanation site.
import { AI_ACT_CAVEAT, AI_ACT_SCOPE } from "../lib/aiActScope";
import { nameOfKey } from "../lib/modelNames";

/** The label a bar shows where the column's name would mislead. `cross_border` is PaySim's transaction-type flag (TRANSFER or CASH_OUT), and PaySim
 *  records no geography, so a bar reading "cross_border +1.465" reads as a geography effect. The column keeps its name in the data and the models.
 *  Finance's bars read PaySim's columns until F7b (Round 86); since then they are AMLworld's own 114 input names, which this map does not touch. */
const BAR_LABEL: Record<string, string> = { cross_border: "transfer_or_cash_out" };

export default function ShapPanel({ explanation, provenance, baseline, publishedModel, surfacedBackend,
  isOfReportedClass, hasTreeAttribution, usecase, definitions, otherModelNote }: {
  explanation: any; provenance?: string | null; baseline?: string | null;
  publishedModel?: string | null; surfacedBackend?: string | null;
  isOfReportedClass?: boolean | null;
  /** What the bars explain when it is a different model from the one whose class the page reports, said by the run
   *  that knows it: telecom's in-tab softmax beside the CKKS student's class. */
  otherModelNote?: string | null;
  /** Whether THIS page's model panel renders tree-ensemble attribution. True on telecom only. */
  hasTreeAttribution?: boolean | null;
  /** The use case, for what the EU AI Act would ask of its model. */
  usecase?: string;
  /** What each feature is, from the input's payload, when it says (PP14, Round 86). */
  definitions?: Record<string, string> | null;
}) {
  const aiAct = usecase ? AI_ACT_SCOPE[usecase] : undefined;
  const tops = explanation?.top_features as any[] | undefined;
  // Finance since F7b explains its square network with exact quadratic Shapley values; the other pages a linear model.
  const quadratic = explanation?.method === "exact-quadratic-shap";
  if (!tops?.length) return null;
  const max = Math.max(...tops.map((t) => Math.abs(t.contribution)), 1e-6);
  return (
    <div className="card" style={{ marginTop: 16 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>Why — top features (SHAP)</h3>
        <span className="tag" style={{ fontSize: 12 }}>🔏 signed explanation</span>
      </div>
      {/* WHICH model this explains. The stage runs two inferences - the bundled model on this page's
          own data, and a pinned Hugging Face model on its own corpus - and this attribution is of
          the first. Without saying so, a reader who has just seen "Published model: ResNet-18" in
          the provenance card above will take these bars to be the ResNet's. */}
      <p className="muted small" style={{ marginTop: -2 }}>
        Explains the <b>{provenance ?? "pipeline"}</b> on this page's own data
        {baseline ? <> · reference point: {baseline}</> : null}
        {publishedModel ? (
          // By name with the key beside it, and "not to" (the telecom content review of 2026-12-05: "telecom_ids.qml also
          // ran", and "applies only to a linear model, not for ... (a ResNet or an LSTM)" on a page with neither).
          <> · <b>{nameOfKey(publishedModel)}</b> <code>({publishedModel})</code> also ran on this page, on its own corpus, and
          has <b>no</b> SHAP here: exact {quadratic ? "Shapley values are computed here for a quadratic network" : "linear SHAP applies only to a linear model"},
          not to a neural network of another form, a tree ensemble or a quantum circuit.</>
        ) : null}
        {/* The tree-ensemble attribution exists on ONE page, and getting this gate right took two
            attempts worth recording.
            Originally the sentence sat inside the `publishedModel` clause and promised the block on
            every page. `AttributionRows` renders only where the record carries the two tree measures -
            telecom - so it pointed readers at a block that was not there. But it was worse than that:
            telecom is precisely the page where `publishedModel` is FALSY, so the sentence appeared on
            the four pages WITHOUT the block and never on the one with it.
            The first fix nested it under `hasTreeAttribution` while leaving it inside `publishedModel`,
            which made it appear nowhere at all - correct in the sense that it no longer lied, and
            useless. It belongs outside: whether this page's model panel shows tree attribution has
            nothing to do with whether a published model also ran. */}
        {hasTreeAttribution ? (
          <> · The published <i>random forest</i> on this page <b>does</b> carry attribution — impurity
          and permutation importance, in the model panel above, computed at training time because a
          forest has no closed-form Shapley value.</>
        ) : null}
      </p>
      {/* Which of these two paragraphs applies is a property of WHAT PRODUCED THE SURFACED CLASS, not
          of the page's flow. It was written as a flow property, and the flow is the wrong predicate:
          telecom's flow has no `private_inference` stage, so this said "this page has no encrypted
          inference stage" - while `runEncryptedTelecomStudent` emitted a full set of `encrypted_*`
          metrics and, after Round 37, a card titled "Private inference against plaintext, this run"
          rendered directly above this sentence. Defensible about the stage graph, false about the
          page.

          Worse, with QCNN selected BOTH this paragraph and the warning below rendered at once,
          saying opposite things - because `explanation_is_of_reported_class` was set before the
          branch that decides what surfaced. That flag is now set after it. */}
      {isOfReportedClass ? (
        <p className="muted small" style={{ marginTop: -2 }}>
          These bars explain <b>the same model that produced the class reported above</b> — read them
          as an attribution of that decision.
        </p>
      ) : otherModelNote ? (
        <p className="muted small" style={{ marginTop: -2 }}>{otherModelNote}</p>
      ) : (
        <p className="muted small" style={{ marginTop: -2 }}>
          These bars explain the <b>bundled {quadratic ? "square network" : "linear model"}</b> on this input. On the default CKKS path the
          class this page reports is that same model&apos;s decision, computed under CKKS with a
          garbled-circuit argmax; if the trained QCNN surfaced the class instead, the note below says so,
          and the bars are then not an attribution of it.
        </p>
      )}
      {(surfacedBackend === "qcnn-trained" || surfacedBackend === "qcnn-ckks") && (
        <div className="note" style={{ marginBottom: 8, borderColor: "var(--warn)", color: "var(--warn)" }}>
          ⚠ The class this page surfaces came from the <b>trained QCNN</b> circuit, simulated exactly on a few qubits{surfacedBackend === "qcnn-ckks" ? " and evaluated with its input under CKKS" : ", which runs unencrypted"}, so it is classically simulable at this size. These bars describe the bundled linear model, which is a different decision.
        </div>
      )}
      {tops.map((t, i) => (
        <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, margin: "3px 0" }}>
          <span className="muted" style={{ width: 150, fontSize: 12, textAlign: "right", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{BAR_LABEL[t.feature] ?? t.feature}</span>
          <div style={{ flex: 1, background: "#1a2233", borderRadius: 4, height: 16 }}>
            <div style={{ width: `${Math.max(3, (Math.abs(t.contribution) / max) * 100)}%`, height: "100%", borderRadius: 4, background: t.contribution >= 0 ? "#ff6b6b" : "#4f9dff" }} />
          </div>
          <span className="mono" style={{ width: 66, fontSize: 12, textAlign: "right" }}>{t.contribution >= 0 ? "+" : ""}{Number(t.contribution).toFixed(3)}</span>
        </div>
      ))}
      {/* WHAT EACH BAR IS (PP14). Until F7b (Round 86) finance's names were AML-style labels for PaySim quantities, and
          `cross_border` in particular is a transaction type, because PaySim records no geography; that payload defines
          them, and any payload that does is shown here. Finance's bars now name AMLworld's own inputs. */}
      {definitions && tops.some((t) => definitions[t.feature]) ? (
        <dl className="muted" style={{ fontSize: 12, margin: "6px 0 0" }}>
          {tops.filter((t) => definitions[t.feature]).map((t) => (
            <div key={t.feature} style={{ display: "flex", gap: 6 }}>
              <dt className="mono" style={{ minWidth: 90 }}>{BAR_LABEL[t.feature] ?? t.feature}</dt>
              <dd style={{ margin: 0 }}>{BAR_LABEL[t.feature] ? <>Column <code>{t.feature}</code> in the data. </> : null}{definitions[t.feature]}</dd>
            </div>
          ))}
        </dl>
      ) : null}
      <p className="muted" style={{ fontSize: 12, marginTop: 6 }}>
        red = pushes toward the flagged class · blue = away · {quadratic
          ? "exact Shapley values of the quadratic network, its pairwise terms split evenly between their two features"
          : "exact linear SHAP"} for independent features, signed with ML-DSA under a key made for this run: it shows the record is unchanged, not who signed it
      </p>
      {aiAct ? (
        <p className="muted" style={{ fontSize: 12, marginTop: 2 }}>
          EU AI Act Art. 13 (transparency for high-risk systems). {aiAct.text} {AI_ACT_CAVEAT}
        </p>
      ) : null}
    </div>
  );
}
