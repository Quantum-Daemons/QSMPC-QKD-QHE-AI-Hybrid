/**
 * A C2PA manifest store embedded in unstructured text (Round 86, batch 24, AI5), as C2PA 2.5 Appendix A.8 describes it:
 * the store wrapped in a C2PATextManifestWrapper (magic "C2PATXT\0", version 1, a big-endian length, the JUMBF, then
 * padding), each byte written as a Unicode variation selector (0x00 to 0x0F as U+FE00 to U+FE0F, 0x10 to 0xFF as
 * U+E0100 to U+E01EF), the whole run preceded by one U+FEFF and placed at the end of the text. The appendix says the
 * method "remains under review and may be subject to change", and many systems strip such characters, so the tool
 * says so where it offers it.
 *
 * The data hash excludes the wrapper's bytes, U+FEFF included, as UTF-8 byte offsets in the text as stored, and is
 * computed over what remains after normalising it to NFC (A.8.6, section 14.12.1.3.1). The wrapper's length is made
 * deterministic by A.8.5's procedure: the exclusion is the worst case E = 3 + (13 + M) x 4 + 6 for a store of M bytes,
 * and the gap to the wrapper's actual length is filled with (G - 4(G mod 3)) / 3 bytes of 0x00 then G mod 3 bytes of
 * 0x10. A text that carries more than one valid wrapper is treated as carrying none (A.8.4.1).
 */
import { buildManifestStore, type BuildInput, type Exclusion } from "./manifest";

export class TextError extends Error {}

const MAGIC = Uint8Array.of(0x43, 0x32, 0x50, 0x41, 0x54, 0x58, 0x54, 0x00); // C2PATXT\0
const HEADER = 13;

export const byteToSelector = (b: number): number => (b <= 0x0f ? 0xfe00 + b : 0xe0100 + (b - 16));
export function selectorToByte(cp: number): number | null {
  if (cp >= 0xfe00 && cp <= 0xfe0f) return cp - 0xfe00;
  if (cp >= 0xe0100 && cp <= 0xe01ef) return cp - 0xe0100 + 16;
  return null;
}
const utf8Width = (b: number) => (b <= 0x0f ? 3 : 4);

/** A.8.5.1's deterministic wrapper length, in UTF-8 bytes, for a store of `m` bytes. */
export const targetLength = (m: number) => 3 + (HEADER + m) * 4 + 6;

/** The wrapper's bytes for a store, padded to the target length by A.8.5.2. */
export function wrapperBytes(store: Uint8Array): Uint8Array {
  const head = new Uint8Array(HEADER);
  head.set(MAGIC, 0);
  head[8] = 1;
  new DataView(head.buffer).setUint32(9, store.length);
  let actual = 3;
  for (const b of head) actual += utf8Width(b);
  for (const b of store) actual += utf8Width(b);
  const gap = targetLength(store.length) - actual;
  const fours = gap % 3;
  const threes = (gap - 4 * fours) / 3;
  if (gap < 0 || !Number.isInteger(threes) || threes < 0) throw new TextError(`a padding gap of ${gap} that 3a + 4b cannot fill`);
  const out = new Uint8Array(HEADER + store.length + threes + fours);
  out.set(head, 0);
  out.set(store, HEADER);
  out.fill(0x10, HEADER + store.length + threes);
  return out;
}

/** U+FEFF and the wrapper's bytes as variation selectors. */
export function encodeWrapper(store: Uint8Array): string {
  const parts: string[] = ["\uFEFF"];
  for (const b of wrapperBytes(store)) parts.push(String.fromCodePoint(byteToSelector(b)));
  return parts.join("");
}

const utf8 = new TextEncoder();
const strictUtf8 = new TextDecoder("utf-8", { fatal: true });

export function isUtf8(bytes: Uint8Array): boolean {
  try {
    strictUtf8.decode(bytes);
    return true;
  } catch {
    return false;
  }
}

/** The text hash of A.8.6.1: the bytes without the exclusions, decoded, normalised to NFC, encoded as UTF-8. */
export function normalisedRemainder(bytes: Uint8Array, exclusions: Exclusion[]): Uint8Array {
  const kept: Uint8Array[] = [];
  let at = 0;
  for (const e of exclusions) {
    if (e.start < at || e.start + e.length > bytes.length) throw new TextError("exclusions out of order, overlapping or past the text");
    kept.push(bytes.subarray(at, e.start));
    at = e.start + e.length;
  }
  kept.push(bytes.subarray(at));
  let n = 0;
  for (const k of kept) n += k.length;
  const joined = new Uint8Array(n);
  let p = 0;
  for (const k of kept) {
    joined.set(k, p);
    p += k.length;
  }
  let s: string;
  try {
    s = strictUtf8.decode(joined);
  } catch {
    throw new TextError("the text without the wrapper is not UTF-8");
  }
  return utf8.encode(s.normalize("NFC"));
}

/** The text (UTF-8 bytes) with a new manifest store in a wrapper at its end, and the store's bytes. */
export function embedInText(text: Uint8Array, input: Omit<BuildInput, "asset" | "exclusions">): { text: Uint8Array; store: Uint8Array; exclusion: Exclusion } {
  if (!isUtf8(text)) throw new TextError("not UTF-8 text");
  if (findWrappers(text).length) throw new TextError("this text already carries a manifest; the tool writes new manifests only");
  const asset = normalisedRemainder(text, []);
  const start = text.length;
  // A.8.5.2: build with a placeholder, record E for the store's size, rebuild until the size stops changing.
  let length = 0;
  let store = buildManifestStore({ ...input, asset, exclusions: [{ start, length }] });
  for (let pass = 0; pass < 4 && targetLength(store.length) !== length; pass++) {
    length = targetLength(store.length);
    store = buildManifestStore({ ...input, asset, exclusions: [{ start, length }] });
  }
  const e = targetLength(store.length);
  if (e !== length) throw new TextError("the store's size did not settle");
  const block = utf8.encode(encodeWrapper(store));
  if (block.length !== e) throw new TextError(`the wrapper is ${block.length} bytes where ${e} was recorded`);
  const out = new Uint8Array(text.length + block.length);
  out.set(text, 0);
  out.set(block, text.length);
  return { text: out, store, exclusion: { start, length: e } };
}

interface Found {
  store: Uint8Array;
  exclusion: Exclusion;
}

/** Every valid wrapper in the text, with its UTF-8 byte range (A.8.4.2's detection). */
export function findWrappers(bytes: Uint8Array): Found[] {
  let s: string;
  try {
    s = strictUtf8.decode(bytes);
  } catch {
    return [];
  }
  const out: Found[] = [];
  let byteAt = 0;
  const cps = Array.from(s);
  for (let i = 0; i < cps.length; i++) {
    const ch = cps[i];
    const width = utf8.encode(ch).length;
    if (ch === "\uFEFF") {
      const vals: number[] = [];
      let j = i + 1;
      let runBytes = 0;
      for (; j < cps.length; j++) {
        const b = selectorToByte(cps[j].codePointAt(0)!);
        if (b === null) break;
        vals.push(b);
        runBytes += cps[j].length === 2 ? 4 : 3;
      }
      const raw = Uint8Array.from(vals);
      if (raw.length >= HEADER && MAGIC.every((m, k) => raw[k] === m) && raw[8] === 1) {
        const m = new DataView(raw.buffer).getUint32(9);
        if (HEADER + m <= raw.length) out.push({ store: raw.slice(HEADER, HEADER + m), exclusion: { start: byteAt, length: width + runBytes } });
      }
    }
    byteAt += width;
  }
  return out;
}

/** The store a text carries, or null when it carries none or more than one (A.8.4.1). */
export function storeInText(bytes: Uint8Array): Found | null {
  const found = findWrappers(bytes);
  return found.length === 1 ? found[0] : null;
}
