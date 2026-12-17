import type { Actor, WalkedStep } from "../../lib/qkdn/procedures";
import { ICON_FOR, QkdnIcon, ShareholderIcon } from "./ssnIcons";
import { ELEMENT_BOX, VIEWBOX, holderBoxes } from "../../lib/qkdn/ssnLayout";

/**
 * The functional elements of ITU-T Y.3808 clause 10, with the acting one lit as a walk steps through.
 *
 * WHY SVG AND NOT CANVAS OR THREE.JS. The owner offered Canvas2D and three.js on 2026-12-17, and both
 * are in the tree. This figure is SVG because its labels are the thing being checked: the layout gate
 * measures text overlap and horizontal overflow at 320 px in two fonts, the contrast gate composites
 * label colours, and the walk's readout is read from the DOM. Text drawn into a canvas is invisible to
 * all three, and a three.js scene is invisible to a screen reader. The 3D view worth building here is
 * the share-routing topology of clause 14, which is a graph rather than a block diagram, and it can
 * come later without moving this.
 *
 * The animation is the highlight moving with the step index, not a tween: a reader stepping through
 * with the keyboard sees exactly what a reader watching the play-through sees, and `prefers-reduced-
 * motion` has nothing to disable because nothing moves on its own.
 *
 * NOT A TOPOLOGY OF ANYTHING DEPLOYED. Every element here is this one browser tab. The QKDN band is a
 * key pool in memory; there is no QKD link, no key management entity and no ETSI GS QKD 014 or 020
 * call. The trusted-node boxes exist because steps 6, 7, 8 and 9 of the appendix turn on whether two
 * elements share one, which changes what the walk spends - not because anything here is distributed.
 */

type Placed = { id: Actor; x: number; y: number; label: string; sub: string };

/** Clause 10's elements, plus the owner and the two controllers the appendix's steps involve. */
function place(n: number): { boxes: Placed[]; holders: ReturnType<typeof holderBoxes> } {
  const boxes: Placed[] = [
    { id: "SSN data owner", x: 14, y: 54, label: "SSN data owner", sub: "holds the original data" },
    { id: "SSA", x: 236, y: 54, label: "SSA", sub: "makes and rebuilds shares" },
    { id: "SSN controller", x: 530, y: 54, label: "SSN controller", sub: "drives the sharing, picks routes" },
    { id: "QKDN controller", x: 770, y: 54, label: "QKDN controller", sub: "optional: routes, key reserve" },
  ];
  return { boxes, holders: holderBoxes(n) };
}

const lit = (on: boolean) => (on ? "var(--accent-2)" : "var(--border)");
const litWidth = (on: boolean) => (on ? 2.4 : 1.2);

export interface SsnArchitectureProps {
  n: number;
  sameTrustedNode: boolean;
  /** The step being shown, or null before a walk has run. */
  active: WalkedStep | null;
  /** Which shareholders currently hold a share, for the store count under each. */
  holding: number[];
}

export default function SsnArchitecture({ n, sameTrustedNode, active, holding }: SsnArchitectureProps) {
  const { boxes, holders } = place(n);
  const from = active?.from ?? null;
  const to = active?.to ?? null;
  const isLit = (id: Actor) => from === id || to === id;
  const holderLit = from === "SSN shareholder" || to === "SSN shareholder"
    || from === "other SSN shareholders" || to === "other SSN shareholders";
  const qkdnLit = from === "QKDN" || to === "QKDN";

  const titleId = "ssn-arch-title";
  const descId = "ssn-arch-desc";
  const stepText = active
    ? `Step ${active.n}: ${active.from}${active.to ? ` to ${active.to}` : ""}, ${active.says}.`
    : "No step is running. Press Walk to step through the procedure.";

  return (
    <figure className="figure" style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${VIEWBOX.width} ${VIEWBOX.height}`} role="img" aria-labelledby={`${titleId} ${descId}`}
        style={{ width: "100%", height: "auto" }}>
        <title id={titleId}>
          {"The functional elements of a secure storage network, after ITU-T Y.3808 clause 10"}
        </title>
        <desc id={descId}>
          {`A block diagram. Across the top: the SSN data owner, the SSA, the SSN controller and, `
            + `optionally, the QKDN controller. A band across the middle is the QKDN, which supplies `
            + `keys. Along the bottom are ${n} SSN shareholders, each holding one share. `
            + (sameTrustedNode
              ? "The SSA and the first shareholder are drawn inside one trusted node, so the share between them needs no pad. "
              : "Each element is drawn in its own trusted node, so every transfer between them needs a pad. ")
            + stepText}
        </desc>

        {/* The QKDN band: the key source for every pad in the walk. */}
        <rect x={14} y={176} width={950} height={62} rx={10}
          fill="var(--bg-2)" stroke={lit(qkdnLit)} strokeWidth={litWidth(qkdnLit)} strokeDasharray="7 5" />
        <g color="var(--quantum)"><QkdnIcon x={22} y={186} /></g>
        <text x={46} y={200} fontSize={13} fontWeight={700} fill="var(--quantum)">QKDN</text>
        <text x={22} y={219} fontSize={11} fill="var(--muted)">
          {"simulated key pool in this tab - no QKD link, no key management entity"}
        </text>
        <text x={742} y={212} fontSize={11.5} fill={qkdnLit ? "var(--accent-2)" : "var(--muted)"}>
          {qkdnLit ? "supplying keys now" : "idle"}
        </text>

        {/* The four named elements along the top. */}
        {boxes.map((b) => {
          const on = isLit(b.id);
          return (
            <g key={b.id}>
              <rect x={b.x} y={b.y} width={ELEMENT_BOX.w} height={ELEMENT_BOX.h} rx={9}
                fill="var(--panel)" stroke={lit(on)} strokeWidth={litWidth(on)} />
              <g color={on ? "var(--accent-2)" : "var(--muted)"}>
                {ICON_FOR[b.id]({ x: b.x + 9, y: b.y + 8 })}
              </g>
              <text x={b.x + 33} y={b.y + 22} fontSize={12.5} fontWeight={700} fill="var(--text)">{b.label}</text>
              <text x={b.x + 10} y={b.y + 40} fontSize={10.5} fill="var(--muted)">{b.sub}</text>
            </g>
          );
        })}

        {/* The shareholders along the bottom. */}
        {holders.map((h) => {
          const on = holderLit;
          const has = holding.includes(h.idx);
          return (
            <g key={h.idx}>
              <rect x={h.x} y={h.y} width={h.w} height={62} rx={9}
                fill="var(--panel)" stroke={lit(on)} strokeWidth={litWidth(on)} />
              <g color={has ? "var(--accent-2)" : "var(--muted)"}>
                <ShareholderIcon x={h.x + 7} y={h.y + 6} />
              </g>
              {/* "Holder N", not "shareholder N": the full term is a third wider than these boxes in
                  DejaVu Sans, which is what a Linux visitor and CI both get. The legend below the
                  figure, the caption and the description all give Y.3808's own term. */}
              <text x={h.x + 28} y={h.y + 20} fontSize={11.5} fontWeight={700} fill="var(--text)">
                {`Holder ${h.idx}`}
              </text>
              <text x={h.x + 8} y={h.y + 38} fontSize={10.5} fill={has ? "var(--accent-2)" : "var(--muted)"}>
                {has ? "holds a share" : "empty"}
              </text>
              <text x={h.x + 8} y={h.y + 53} fontSize={10} fill="var(--muted)">
                {`node ${sameTrustedNode && h.idx === 1 ? "A" : String.fromCharCode(65 + h.idx)}`}
              </text>
            </g>
          );
        })}

        {/* The trusted node that the SSA shares with shareholder 1, when it does. */}
        {sameTrustedNode && holders.length > 0 && (
          <g>
            <rect x={226} y={44} width={ELEMENT_BOX.w + 20} height={ELEMENT_BOX.h + 20} rx={13}
              fill="none" stroke="var(--warn)" strokeWidth={1.1} strokeDasharray="4 4" />
            <text x={236} y={40} fontSize={10.5} fill="var(--warn)">{"trusted node A"}</text>
          </g>
        )}

        {/* The acting flow. Drawn only while a step is showing, so a still figure claims nothing. */}
        {active && active.kind !== "message" && (
          <text x={14} y={262} fontSize={11.5} fill="var(--accent-2)">
            {active.keyBytes > 0
              ? `step ${active.n}: ${active.keyBytes} key bytes spent`
              : `step ${active.n}: no key spent${active.skipped ? ` (${active.skipped})` : ""}`}
          </text>
        )}
      </svg>
      <figcaption className="muted" style={{ fontSize: "0.86rem" }}>
        {"Elements and reference points after ITU-T Y.3808 (09/2024) clause 10; the steps are its "}
        {"Appendix I, paraphrased. Each \u0022Holder\u0022 box is one of the Recommendation's SSN "}
        {"shareholders, and each \u0022node\u0022 line its trusted node. Everything shown runs in this tab."}
      </figcaption>
    </figure>
  );
}
