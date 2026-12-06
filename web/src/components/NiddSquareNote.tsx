/**
 * The caption under the telecom page's 5G-NIDD figure since Round 86's batch 12: what replaced what, and the
 * pre-registered run's figures, read from the network's file (`data/telecom_nidd/square_network.json`), so that no
 * figure here is typed by hand.
 */
import type { TelecomCopies, TelecomSquare } from "../lib/telecomSquareData";

export interface NiddSquareShown {
  figures: TelecomSquare["figures"]; set: string; setName?: string; record: string; split: string;
  /** C9's figures (Round 86, batch 37), when its file loaded. */
  copies?: TelecomCopies;
}

const f4 = (v: number) => v.toFixed(4);

export function NiddSquareNote({ square }: { square?: NiddSquareShown }) {
  if (!square) return null;
  const f = square.figures;
  const b = f.browser[square.set];
  const split = square.split.replace(/ \(references\/[^)]*\)$/, "");
  return (
    <p className="small muted" style={{ marginTop: 6 }}>
      This network replaced the linear student here on 28 November 2026, after its pre-registered run
      met every criterion: on the same flows&apos; split, five new seeds scored a test FLamby metric of{" "}
      {f4(f.test_flamby_mean)} on average (lowest {f4(f.test_flamby_min)}) against the linear student&apos;s{" "}
      {f4(f.control_test_flamby)}, the margins chosen after an earlier run of this recipe had been seen{b
        ? <>; in a Web Worker the slowest of three runs under {square.setName ?? `parameter set ${square.set}`} took {(b.slowest_total_ms / 1000).toFixed(1)} s</>
        : null}{" "}
      (<code>{square.record}</code>). The agreement is between the encrypted and the plaintext network on the same flows and
      does not depend on the split; the network&apos;s accuracy does. These flows are {split}.{square.copies
        ? <CopiesSentence c={square.copies} /> : null}
    </p>
  );
}

const pct = (v: number) => `${(100 * v).toFixed(1)}%`;
const list = (xs: string[]) => xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`;

/** C9, as pre-registered: its criterion 1 failed, so the copy-free figure stands beside the all-test one (the owner's
 * choice of 2026-12-06). Every figure is read from the file the record gives. */
function CopiesSentence({ c }: { c: TelecomCopies }) {
  const small = Object.entries(c.too_small_to_read).map(([k, n]) => `${k} (${n})`);
  return (
    <>
      {" "}A pre-registered check found that {pct(c.share)} of these test flows ({c.with_copy.toLocaleString("en-US")} of{" "}
      {c.test_flows.toLocaleString("en-US")}) repeat a training flow exactly, inputs and label; nearly every flow of{" "}
      {list(c.nearly_every_flow_a_copy)} is such a copy. On the {c.copy_free_flows.toLocaleString("en-US")} flows without
      one, the exported network&apos;s FLamby metric is {f4(c.square_copy_free_flamby)} (95% interval{" "}
      {f4(c.square_copy_free_interval[0])} to {f4(c.square_copy_free_interval[1])}) against{" "}
      {f4(c.square_all_flamby)} on all of them, and the linear student&apos;s is {f4(c.control_copy_free_flamby)}
      {small.length ? <>; {list(small)} keep too few flows to read</> : null} (<code>{c.record}</code>).{c.resplit
        ? <ResplitSentence r={c.resplit} /> : null}
    </>
  );
}

/** C9c, as pre-registered and on the owner's choice of 2026-12-06: the recipe retrained once the copies are gone. */
function ResplitSentence({ r }: { r: NonNullable<TelecomCopies["resplit"]> }) {
  return (
    <>
      {" "}With the copies removed before the split instead ({r.rows_kept.toLocaleString("en-US")} of{" "}
      {r.rows.toLocaleString("en-US")} rows kept), the same recipe trained on {r.seeds} new seeds scores{" "}
      {f4(r.square_min)} to {f4(r.square_max)} (mean {f4(r.square_mean)}) on {r.test_flows.toLocaleString("en-US")} test
      flows, against the linear student&apos;s {f4(r.control)} (<code>{r.record}</code>).
    </>
  );
}
