import { Fragment, createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";

/**
 * A fixed line under a chart that shows the point being read, in place of a floating tooltip.
 *
 * WHY (Round 74, by the user's decision). WCAG 2.2 SC 1.4.13 asks that content shown on hover can
 * itself be hovered. Recharts' tooltip follows the pointer with `pointer-events: none`, so it never
 * can be. A line in the page flow is not hover content at all: it is always there, covers nothing,
 * and keeps the last point read for a screen magnifier, a touch screen or a reader who paused. As a
 * polite live region it also announces each point a keyboard user arrows to; a chart surface is
 * `role="application"`, where a floating box is not read aloud.
 *
 * HOW IT IS WIRED. Recharts finds a chart's tooltip by component type, and its keyboard layer
 * (`accessibilityLayer`) stops working without one, so every chart still carries a `<Tooltip>`, with
 * `content={<ReadoutTooltip />}`. Recharts calls that with the active payload and the Tooltip's own
 * `formatter` and `labelFormatter`; it renders the values through a portal into this component's
 * line instead of beside the pointer, so the floating box stays empty. The highlight recharts draws
 * on the active category is kept, and hidden once the chart has neither hover nor focus
 * (`styles.css`).
 */

interface ReadoutContextValue {
  el: HTMLElement | null;
  hint: string;
  last: { current: ReactNode };
}

const ReadoutContext = createContext<ReadoutContextValue | null>(null);

export const HINT_KEYBOARD = "Hover the chart, or focus it and press the arrow keys, to read a point here.";
export const HINT_POINTER = "Hover a point to read its values here.";

export function ChartReadout({ hint, children }: { hint: string; children: ReactNode }) {
  const [el, setEl] = useState<HTMLParagraphElement | null>(null);
  const last = useRef<ReactNode>(null);
  // Recharts' keyboard layer takes the chart's container once, when the chart mounts (recharts 2.15's
  // AccessibilityManager: set in componentDidMount, never updated). A chart that mounts in a hidden panel (the Models
  // panel keeps every tab mounted) is measured at width 0, renders no container, and its arrow keys then threw
  // "Cannot read properties of undefined (reading 'getBoundingClientRect')" once its tab was shown (found by the live
  // walk on 2026-12-02: genomics' "Share flagged high-risk" chart). So the chart is mounted again each time its box goes
  // from no width to a width, and the layer is handed a container that exists. recharts 3 (since Round 86's batch 38)
  // has no AccessibilityManager class; the remount is kept, and the walk's UX77 check still reads such a tab's chart by
  // keyboard on 3.11.3 (2026-12-07).
  const box = useRef<HTMLDivElement>(null);
  const [mount, setMount] = useState(0);
  useEffect(() => {
    const node = box.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    let hidden = node.getBoundingClientRect().width === 0;
    const observer = new ResizeObserver((entries) => {
      const width = entries[0]?.contentRect.width ?? 0;
      if (width > 0 && hidden) setMount((n) => n + 1);
      hidden = width === 0;
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return (
    <ReadoutContext.Provider value={{ el, hint, last }}>
      <div className="chart-with-readout" ref={box}>
        <Fragment key={mount}>{children}</Fragment>
        <p ref={setEl} className="chart-readout" role="status" />
      </div>
    </ReadoutContext.Provider>
  );
}

/** The enclosing readout line, for a layer that is not a recharts Tooltip: `CanvasMarks` writes the
 *  point under the pointer into it (Round 85). Null outside a `ChartReadout`. */
export function useReadoutLine(): ReadoutContextValue | null {
  return useContext(ReadoutContext);
}

type Entry = { name?: unknown; value?: unknown; unit?: unknown; dataKey?: unknown; payload?: unknown };
/** `label` is the hovered category or x value: a formatter that reads every series at that value, not at the series'
 *  own point, needs it (the genomics curves, whose lines each have their own x; the content review of 2026-12-05). */
type Formatter = (value: unknown, name: unknown, entry: Entry, index: number, payload: Entry[], label?: unknown) => unknown;

/** A number as the tooltip would have shown it, without sixteen digits of float. */
function show(v: unknown): string {
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return String(v);
    return Number.isInteger(v) ? v.toLocaleString("en-US") : String(Number(v.toPrecision(6)));
  }
  return String(v ?? "");
}

/** The Tooltip `content` that writes into the readout. Recharts supplies every prop. */
export function ReadoutTooltip(props: {
  active?: boolean; payload?: Entry[]; label?: unknown; formatter?: Formatter;
  labelFormatter?: (label: unknown, payload: Entry[]) => ReactNode; labelName?: string;
}) {
  const ctx = useContext(ReadoutContext);
  if (!ctx?.el) return null;
  const { active, payload, label, formatter, labelFormatter, labelName } = props;
  if (active && payload?.length) {
    const items = payload.map((entry, i) => {
      const out = formatter ? formatter(entry.value, entry.name, entry, i, payload, label) : entry.value;
      const [value, name] = Array.isArray(out) ? out : [out, entry.name];
      return `${show(name)} ${show(value)}${entry.unit ? String(entry.unit) : ""}`;
    });
    const head = label == null || label === "" ? null
      : labelFormatter ? labelFormatter(label, payload) : `${labelName ? `${labelName} ` : ""}${show(label)}`;
    ctx.last.current = (
      <>
        {head != null ? <b>{head}: </b> : null}
        {items.join(" · ")}
      </>
    );
  }
  return createPortal(ctx.last.current ?? <span className="muted">{ctx.hint}</span>, ctx.el);
}
