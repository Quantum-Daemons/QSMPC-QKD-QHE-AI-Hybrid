/**
 * JUMBF boxes (ISO 19566-5) as C2PA 2.5 uses them, for the C2PA tool (Round 86, batch 24, AI5): write and read the
 * manifest store, and hash a box the way a hashed URI covers it.
 *
 * A box is a 4-byte big-endian length (the whole box, header included) and a 4-byte type. A JUMBF superbox ("jumb")
 * holds a description box ("jumd") and then content boxes; the description box holds the 16-byte type UUID, a toggles
 * byte and, because C2PA 2.5 section 11.5.3.2 requires the Requestable and Label Present toggles, a null-terminated
 * UTF-8 label. C2PA's types and labels are those of its Table 2 (section 11.5). A hashed URI covers a superbox's
 * description box and content boxes but not the superbox's own header (section 9.4.2.3).
 *
 * The reader refuses a length below 8, the 64-bit and to-the-end length forms (which nothing here writes), a box
 * running past its parent, a superbox whose first box is not a description box, a missing or unterminated label, a
 * label with the characters section 11.5.3.3 forbids, and nesting deeper than a manifest store has.
 */

export class JumbfError extends Error {}

/** C2PA's JUMBF type UUIDs (section 11.5, Table 2) and the CBOR and JSON content types (ISO 19566-5 Annex B). */
export const JUMBF_TYPE = {
  manifestStore: "63327061-0011-0010-8000-00AA00389B71", // c2pa
  manifest: "63326D61-0011-0010-8000-00AA00389B71", // c2ma
  updateManifest: "6332756D-0011-0010-8000-00AA00389B71", // c2um
  assertionStore: "63326173-0011-0010-8000-00AA00389B71", // c2as
  claim: "6332636C-0011-0010-8000-00AA00389B71", // c2cl
  claimSignature: "63326373-0011-0010-8000-00AA00389B71", // c2cs
  cbor: "63626F72-0011-0010-8000-00AA00389B71", // cbor
  json: "6A736F6E-0011-0010-8000-00AA00389B71", // json
} as const;

const TOGGLE_REQUESTABLE = 0x01;
const TOGGLE_LABEL = 0x02;

export function uuidBytes(uuid: string): Uint8Array {
  const h = uuid.replace(/-/g, "");
  if (!/^[0-9A-Fa-f]{32}$/.test(h)) throw new JumbfError(`${uuid} is not a UUID`);
  return Uint8Array.from(h.match(/../g)!.map((x) => parseInt(x, 16)));
}

function uuidString(b: Uint8Array): string {
  const h = Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("").toUpperCase();
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

function concat(parts: Uint8Array[]): Uint8Array {
  let n = 0;
  for (const p of parts) n += p.length;
  const out = new Uint8Array(n);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

/** A plain box: length, four-character type, payload. */
export function box(type: string, ...payload: Uint8Array[]): Uint8Array {
  if (!/^[\x20-\x7e]{4}$/.test(type)) throw new JumbfError(`${JSON.stringify(type)} is not a four-character box type`);
  const body = concat(payload);
  const out = new Uint8Array(8 + body.length);
  new DataView(out.buffer).setUint32(0, out.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(body, 8);
  return out;
}

/** C2PA 2.5 section 11.5.3.3: no C0 or C1 control, no '/', ';', '?' or '#', no U+FEFF, U+FFFF or surrogate. */
export function checkLabel(label: string): void {
  if (label.length === 0) throw new JumbfError("an empty label");
  for (const ch of label) {
    const c = ch.codePointAt(0)!;
    if (c <= 0x1f || (c >= 0x7f && c <= 0x9f) || "/;?#".includes(ch) || c === 0xfeff || c === 0xffff || (c >= 0xd800 && c <= 0xdfff)) {
      throw new JumbfError(`the label ${JSON.stringify(label)} has a character section 11.5.3.3 forbids`);
    }
  }
}

/** A description box with C2PA's toggles (Requestable and Label Present) and the label. */
export function description(type: string, label: string): Uint8Array {
  checkLabel(label);
  return box("jumd", uuidBytes(type), Uint8Array.of(TOGGLE_REQUESTABLE | TOGGLE_LABEL), new TextEncoder().encode(label), Uint8Array.of(0));
}

/** A JUMBF superbox: its description box, then its content boxes. */
export function superbox(type: string, label: string, ...contents: Uint8Array[]): Uint8Array {
  return box("jumb", description(type, label), ...contents);
}

/** An assertion or claim superbox holding one CBOR content box. */
export function cborSuperbox(type: string, label: string, cbor: Uint8Array): Uint8Array {
  return superbox(type, label, box("cbor", cbor));
}

// ---- Reading ---------------------------------------------------------------------------------------------------------

export interface Box {
  type: string;
  /** The whole box, header included. */
  raw: Uint8Array;
  payload: Uint8Array;
}

export interface Superbox {
  /** The description's type UUID, upper case with hyphens. */
  type: string;
  label: string;
  toggles: number;
  raw: Uint8Array;
  /** The bytes a hashed URI covers: the description box and the content boxes, without the superbox header. */
  hashed: Uint8Array;
  /** Content boxes that are not superboxes. */
  contents: Box[];
  children: Superbox[];
}

export function readBoxes(buf: Uint8Array): Box[] {
  const out: Box[] = [];
  let at = 0;
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  while (at < buf.length) {
    if (at + 8 > buf.length) throw new JumbfError(`a box header at ${at} runs past its parent`);
    const len = view.getUint32(at);
    if (len === 0 || len === 1) throw new JumbfError("a to-the-end or 64-bit box length, which C2PA's boxes here do not use");
    if (len < 8) throw new JumbfError(`a box length of ${len}`);
    if (at + len > buf.length) throw new JumbfError(`a box at ${at} claims ${len} bytes its parent does not have`);
    const type = String.fromCharCode(...buf.subarray(at + 4, at + 8));
    out.push({ type, raw: buf.subarray(at, at + len), payload: buf.subarray(at + 8, at + len) });
    at += len;
  }
  return out;
}

export function readSuperbox(raw: Uint8Array, depth = 0): Superbox {
  if (depth > 8) throw new JumbfError("JUMBF nested deeper than a manifest store has");
  const [outer, ...rest] = readBoxes(raw);
  if (!outer || rest.length || outer.type !== "jumb") throw new JumbfError("not a single JUMBF superbox");
  const [jumd, ...inner] = readBoxes(outer.payload);
  if (!jumd || jumd.type !== "jumd") throw new JumbfError("a superbox whose first box is not its description box");
  const d = jumd.payload;
  if (d.length < 17) throw new JumbfError("a description box too short for its type and toggles");
  const toggles = d[16];
  if (!(toggles & TOGGLE_LABEL)) throw new JumbfError("a description box without a label (C2PA 2.5 section 11.5.3.2)");
  const end = d.indexOf(0, 17);
  if (end < 0) throw new JumbfError("a label without its terminating null");
  let label: string;
  try {
    label = new TextDecoder("utf-8", { fatal: true }).decode(d.subarray(17, end));
  } catch {
    throw new JumbfError("a label that is not UTF-8");
  }
  checkLabel(label);
  const children: Superbox[] = [];
  const contents: Box[] = [];
  for (const b of inner) {
    if (b.type === "jumb") children.push(readSuperbox(b.raw, depth + 1));
    else contents.push(b);
  }
  return { type: uuidString(d.subarray(0, 16)), label, toggles, raw: outer.raw, hashed: outer.payload, contents, children };
}

/** The single CBOR content box of an assertion or claim superbox. */
export function cborContent(s: Superbox): Uint8Array {
  const cbor = s.contents.filter((b) => b.type === "cbor");
  if (cbor.length !== 1) throw new JumbfError(`${s.label} holds ${cbor.length} CBOR content boxes, not one`);
  return cbor[0].payload;
}

/**
 * Resolve a self#jumbf URI relative to a manifest, or to the store when it starts with "/" (section 9.4.2.1); a label
 * that two children share is unresolved (section 9.4.1), as is "..".
 */
export function resolve(store: Superbox, manifest: Superbox, uri: string): Superbox | null {
  const m = uri.match(/^self#jumbf=(.+)$/);
  if (!m || m[1].includes("..")) return null;
  let path = m[1];
  let node: Superbox;
  if (path.startsWith("/")) {
    const parts = path.slice(1).split("/");
    if (parts.shift() !== store.label) return null;
    node = store;
    path = parts.join("/");
  } else {
    node = manifest;
  }
  for (const label of path.split("/").filter(Boolean)) {
    const hits = node.children.filter((c) => c.label === label);
    if (hits.length !== 1) return null;
    node = hits[0];
  }
  return node;
}
