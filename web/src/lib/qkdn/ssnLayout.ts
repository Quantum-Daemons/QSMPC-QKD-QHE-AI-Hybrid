/**
 * Where the architecture figure puts things. Geometry only, no JSX, so the gate can check it.
 *
 * This lives apart from the component because the first version of it shipped a bug a screenshot at
 * the default settings could not show: the shareholder boxes were a fixed 118 units wide while the
 * step between them fell to 115 at eight shareholders, so the last boxes drew over each other. The
 * width is derived from the step now, and `boxesDoNotOverlap` checks every n the page offers rather
 * than the one a reviewer happens to look at.
 */

/** The figure's coordinate space. */
export const VIEWBOX = { width: 980, height: 420 } as const;

/** The four named elements along the top. */
export const ELEMENT_BOX = { w: 186, h: 58 } as const;

/** The shareholder row. */
export const HOLDER_ROW = { y: 300, h: 62, maxWidth: 118, gap: 10, left: 30, right: 950 } as const;

export interface HolderBox { x: number; y: number; w: number; idx: number }

/** The shareholder boxes for n holders, evenly spread and never touching. */
export function holderBoxes(n: number): HolderBox[] {
  const span = HOLDER_ROW.right - HOLDER_ROW.left;
  const step = Math.min(150, span / Math.max(n, 1));
  const w = Math.min(HOLDER_ROW.maxWidth, step - HOLDER_ROW.gap);
  return Array.from({ length: n }, (_, i) => ({
    x: HOLDER_ROW.left + i * step + (span - step * n) / 2,
    y: HOLDER_ROW.y,
    w,
    idx: i + 1,
  }));
}

/** True when no two boxes touch and none leaves the viewBox, for every n the page offers. */
export function boxesDoNotOverlap(maxN = 8): { ok: boolean; detail: string[] } {
  const detail: string[] = [];
  for (let n = 1; n <= maxN; n += 1) {
    const boxes = holderBoxes(n);
    if (boxes.length !== n) detail.push(`n = ${n}: ${boxes.length} boxes`);
    if (boxes[0] && boxes[0].x < 0) detail.push(`n = ${n}: the first box starts at ${boxes[0].x.toFixed(1)}`);
    const last = boxes[boxes.length - 1];
    if (last && last.x + last.w > VIEWBOX.width) {
      detail.push(`n = ${n}: the last box ends at ${(last.x + last.w).toFixed(1)}, past the viewBox`);
    }
    for (let i = 1; i < boxes.length; i += 1) {
      if (boxes[i].x < boxes[i - 1].x + boxes[i - 1].w) {
        detail.push(`n = ${n}: box ${i + 1} starts at ${boxes[i].x.toFixed(1)}, `
          + `inside box ${i} which ends at ${(boxes[i - 1].x + boxes[i - 1].w).toFixed(1)}`);
      }
      if (boxes[i].w <= 0) detail.push(`n = ${n}: box ${i + 1} has width ${boxes[i].w}`);
    }
  }
  return { ok: detail.length === 0, detail };
}
