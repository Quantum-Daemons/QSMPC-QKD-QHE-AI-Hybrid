/**
 * The first sentence of a registry note, for a line that shows it alone.
 *
 * A sentence ends at ".", "!" or "?" before white space and a capital, a bracket or a quote, unless the full stop closes an
 * abbreviation ("et al.", "e.g.", "ch.", an initial) or falls inside an open bracket. Splitting at ". " cut "No trustworthy
 * single number: Engelen et al" and "Mission1 lightweight (ch" on the telecom and satellite pages (the content reviews of
 * 2026-12-05).
 */
const ABBREVIATION = /(?:\bet al|\be\.g|\bi\.e|\bcf|\bvs|\bch|\bFig|\bNo|\bSec|\bEq|\bvol|\bpp|\bRev|\b[A-Z])$/;

export function firstSentence(text: string, minLength = 0): { head: string; rest: string } | null {
  const end = /[.!?](?=\s+[A-Z(`"'])/g;
  for (let m = end.exec(text); m; m = end.exec(text)) {
    const at = m.index + 1;
    if (at < minLength) continue;
    const before = text.slice(0, m.index);
    if (m[0] === "." && ABBREVIATION.test(before)) continue;
    if ((before.match(/\(/g) ?? []).length > (before.match(/\)/g) ?? []).length) continue;
    return { head: text.slice(0, at), rest: text.slice(at).trimStart() };
  }
  return null;
}
