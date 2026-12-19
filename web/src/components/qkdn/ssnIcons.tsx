import type { JSX } from "react";
import type { Actor } from "../../lib/qkdn/procedures";

/**
 * One glyph per functional element of ITU-T Y.3808 clause 10, for the architecture figure.
 *
 * Each is a path on a 24 x 24 grid, drawn in `currentColor` so the figure's lit and unlit strokes
 * carry straight through without a second colour to keep in step. They are decoration: every element
 * keeps its written name beside the glyph, and the figure's `<desc>` names the elements in words, so
 * a reader who cannot see these loses nothing. `aria-hidden` on each is therefore the correct label,
 * not a shortcut - a screen reader that announced "document shape" here would be reading the picture
 * twice.
 *
 * They are deliberately plain: a store, a split, a route, a key, a vault, a wave. Y.3808 has no
 * iconography of its own, so anything more specific would be inventing a visual vocabulary and
 * attributing it to the Recommendation.
 */

const common = {
  width: 18,
  height: 18,
  viewBox: "0 0 24 24",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.7,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true as const,
  focusable: "false" as const,
};

/** The data owner: a document, because what it holds is the original data. */
export const OwnerIcon = (p: { x?: number; y?: number }) => (
  <svg {...common} x={p.x} y={p.y}>
    <path d="M6 3h8l4 4v14H6z" />
    <path d="M14 3v4h4" />
    <path d="M9 12h6M9 16h6" />
  </svg>
);

/** The agent: one thing becoming many, which is what making shares is. */
export const AgentIcon = (p: { x?: number; y?: number }) => (
  <svg {...common} x={p.x} y={p.y}>
    <path d="M4 12h5" />
    <path d="M9 12c3 0 3-6 6-6h5" />
    <path d="M9 12c3 0 3 6 6 6h5" />
    <circle cx="4" cy="12" r="1.6" />
  </svg>
);

/** The SSN controller: it picks the routes, so a path through nodes. */
export const ControllerIcon = (p: { x?: number; y?: number }) => (
  <svg {...common} x={p.x} y={p.y}>
    <circle cx="5" cy="6" r="2" />
    <circle cx="19" cy="12" r="2" />
    <circle cx="5" cy="18" r="2" />
    <path d="M7 6.8 17 11.2M17 12.8 7 17.2" />
  </svg>
);

/** The QKDN controller: key management, so a key over a dial. */
export const QkdnControllerIcon = (p: { x?: number; y?: number }) => (
  <svg {...common} x={p.x} y={p.y}>
    <circle cx="8" cy="9" r="3.4" />
    <path d="M10.6 11.4 19 19.8M16 17l2-2M18.4 19.4l1.6-1.6" />
    <path d="M4 20h6" />
  </svg>
);

/** A shareholder: a vault, because its one job is to hold a share and give it back. */
export const ShareholderIcon = (p: { x?: number; y?: number }) => (
  <svg {...common} x={p.x} y={p.y}>
    <rect x="3.5" y="4.5" width="17" height="15" rx="2" />
    <circle cx="12" cy="12" r="3.2" />
    <path d="M12 8.8v1.4M12 13.8v1.4" />
  </svg>
);

/** The QKDN itself: a quantum channel, so a wave. */
export const QkdnIcon = (p: { x?: number; y?: number }) => (
  <svg {...common} x={p.x} y={p.y}>
    <path d="M2 14c2.5 0 2.5-6 5-6s2.5 6 5 6 2.5-6 5-6 2.5 6 5 6" />
    <path d="M4 19h16" strokeDasharray="2 3" />
  </svg>
);

/** The glyph for each actor the procedures name. */
export const ICON_FOR: Record<Actor, (p: { x?: number; y?: number }) => JSX.Element> = {
  "SSN data owner": OwnerIcon,
  SSA: AgentIcon,
  "SSN controller": ControllerIcon,
  "QKDN controller": QkdnControllerIcon,
  "SSN shareholder": ShareholderIcon,
  "other SSN shareholders": ShareholderIcon,
  QKDN: QkdnIcon,
};
