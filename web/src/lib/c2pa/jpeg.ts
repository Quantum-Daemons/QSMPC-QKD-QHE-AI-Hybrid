/**
 * A C2PA manifest store embedded in a JPEG (Round 86, batch 24, AI5): C2PA 2.5 Appendix A.3.1 puts it in APP11 marker
 * segments as JPEG XT boxes (ISO 19566-5 D.2), and section 16.3.1.3 has the data hash exclude the APP11 markers and
 * lengths with the segments, all of them in one contiguous range.
 *
 * Each segment's contents are the Common Identifier "JP", a Box Instance Number, a packet sequence number Z counting
 * from 1, and a slice of the store; every segment after the first repeats the store's own LBox and TBox before its
 * slice, as JPEG XT requires when the box is under 2^32 - 8 bytes. The slices are 64,000 bytes, below the 65,533 a
 * segment can carry. This writes them after the last APP0 (JFIF) segment, or right after SOI when there is none, with
 * Box Instance Number 0x0211, the arrangement the C2PA SDK (c2pa-rs) writes and reads.
 *
 * The reader walks the marker segments up to SOS, refuses a length past the file, and gathers the APP11 segments that
 * carry the c2pa box in order of Z. A JPEG that already carries a manifest is refused rather than updated.
 */
import { buildManifestStore, type BuildInput, type Exclusion } from "./manifest";

export class JpegError extends Error {}

const SLICE = 64000;
const EN = Uint8Array.of(0x02, 0x11);
const C2PA_TYPE_PREFIX = Uint8Array.of(0x63, 0x32, 0x70, 0x61); // "c2pa", the first four bytes of the store's type UUID

export interface Segment {
  marker: number;
  /** Offset of the 0xFF that starts the marker. */
  start: number;
  /** Marker, length field and contents. */
  size: number;
  contents: Uint8Array;
}

/** The marker segments from SOI up to (not including) SOS. */
export function readSegments(jpeg: Uint8Array): Segment[] {
  if (jpeg.length < 4 || jpeg[0] !== 0xff || jpeg[1] !== 0xd8) throw new JpegError("not a JPEG (no SOI)");
  const out: Segment[] = [];
  let at = 2;
  while (at < jpeg.length) {
    if (jpeg[at] !== 0xff) throw new JpegError(`expected a marker at ${at}`);
    let m = at + 1;
    while (m < jpeg.length && jpeg[m] === 0xff) m++; // fill bytes
    if (m >= jpeg.length) throw new JpegError("the file ends inside a marker");
    const marker = jpeg[m];
    if (marker === 0xda || marker === 0xd9) break; // SOS: the entropy-coded data follows; EOI: the end
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) throw new JpegError(`a standalone marker 0xFF${marker.toString(16)} before SOS`);
    if (m + 3 > jpeg.length) throw new JpegError("a segment length runs past the file");
    const len = (jpeg[m + 1] << 8) | jpeg[m + 2];
    if (len < 2 || m + 1 + len > jpeg.length) throw new JpegError(`a segment at ${at} claims ${len} bytes the file does not have`);
    out.push({ marker, start: at, size: m + 1 + len - at, contents: jpeg.subarray(m + 3, m + 1 + len) });
    at = m + 1 + len;
  }
  return out;
}

function isC2paFirst(c: Uint8Array): boolean {
  return c.length > 28 && c[0] === 0x4a && c[1] === 0x50 && C2PA_TYPE_PREFIX.every((b, i) => c[24 + i] === b);
}

/** The store a JPEG carries in APP11, or null when it has none. */
export function storeInJpeg(jpeg: Uint8Array): { store: Uint8Array; exclusion: Exclusion } | null {
  const app11 = readSegments(jpeg).filter((s) => s.marker === 0xeb);
  const first = app11.findIndex((s) => isC2paFirst(s.contents));
  if (first < 0) return null;
  const en = app11[first].contents.subarray(2, 4);
  const parts = [app11[first].contents.subarray(8)];
  let last = app11[first];
  for (let i = first + 1, z = 2; i < app11.length; i++) {
    const c = app11[i].contents;
    if (c.length < 16 || c[0] !== 0x4a || c[1] !== 0x50 || c[2] !== en[0] || c[3] !== en[1]) continue;
    const seq = new DataView(c.buffer, c.byteOffset + 4, 4).getUint32(0);
    if (seq !== z) throw new JpegError(`APP11 packet ${seq} where ${z} was expected`);
    if (app11[i].start !== last.start + last.size) throw new JpegError("the APP11 segments of the store are not contiguous (C2PA 2.5 A.3.1)");
    parts.push(c.subarray(16));
    last = app11[i];
    z++;
  }
  let n = 0;
  for (const p of parts) n += p.length;
  const store = new Uint8Array(n);
  let at = 0;
  for (const p of parts) {
    store.set(p, at);
    at += p.length;
  }
  const declared = new DataView(store.buffer).getUint32(0);
  if (declared !== store.length) throw new JpegError(`the store declares ${declared} bytes and the APP11 segments carry ${store.length}`);
  return { store, exclusion: { start: app11[first].start, length: last.start + last.size - app11[first].start } };
}

function segmentsFor(store: Uint8Array): Uint8Array[] {
  const out: Uint8Array[] = [];
  for (let i = 0, z = 1; i < store.length; i += SLICE, z++) {
    const slice = store.subarray(i, Math.min(i + SLICE, store.length));
    const header = z === 1 ? new Uint8Array(0) : store.subarray(0, 8);
    const contentsLength = 8 + header.length + slice.length;
    const seg = new Uint8Array(4 + contentsLength);
    const v = new DataView(seg.buffer);
    seg[0] = 0xff;
    seg[1] = 0xeb;
    v.setUint16(2, contentsLength + 2);
    seg[4] = 0x4a;
    seg[5] = 0x50;
    seg.set(EN, 6);
    v.setUint32(8, z);
    seg.set(header, 12);
    seg.set(slice, 12 + header.length);
    out.push(seg);
  }
  return out;
}

/** The JPEG with a new manifest store in APP11 segments after the last APP0, and the store's bytes. */
export function embedInJpeg(jpeg: Uint8Array, input: Omit<BuildInput, "asset" | "exclusions">): { jpeg: Uint8Array; store: Uint8Array; exclusion: Exclusion } {
  const segs = readSegments(jpeg);
  if (segs.some((s) => s.marker === 0xeb && isC2paFirst(s.contents))) throw new JpegError("this JPEG already carries a manifest (APP11); the tool writes new manifests only");
  const app0 = segs.filter((s) => s.marker === 0xe0);
  const at = app0.length ? app0[app0.length - 1].start + app0[app0.length - 1].size : 2;
  const total = (store: Uint8Array) => segmentsFor(store).reduce((n, s) => n + s.length, 0);
  let length = 0;
  let store = buildManifestStore({ ...input, asset: jpeg, exclusions: [{ start: at, length }] });
  for (let pass = 0; pass < 6 && total(store) !== length; pass++) {
    length = total(store);
    store = buildManifestStore({ ...input, asset: jpeg, exclusions: [{ start: at, length }] });
  }
  if (total(store) !== length) throw new JpegError("the store's size did not settle");
  const block = segmentsFor(store);
  const out = new Uint8Array(jpeg.length + length);
  out.set(jpeg.subarray(0, at), 0);
  let p = at;
  for (const s of block) {
    out.set(s, p);
    p += s.length;
  }
  out.set(jpeg.subarray(at), p);
  return { jpeg: out, store, exclusion: { start: at, length } };
}
