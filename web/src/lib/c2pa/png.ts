/**
 * A C2PA manifest store embedded in a PNG (Round 86, batch 24, AI5): C2PA 2.5 Appendix A.3.2 puts it in an ancillary,
 * private, not-safe-to-copy chunk 'caBX' before the IDAT chunks, and section 16.3.1.4 has the data hash exclude the
 * chunk's length and type with it. This module excludes the whole chunk (length, type, data and CRC), so the hash
 * covers exactly the PNG as it was before the chunk went in.
 *
 * The store's size depends on the exclusion it records, and the exclusion on the store's size, so the chunk is built
 * until the two agree (two or three passes; the CBOR integers change length only at 24, 256 and 65536). The reader
 * checks the signature, every chunk's CRC-32, that IHDR comes first and IEND last, and that there is at most one caBX,
 * before IDAT. A PNG that already carries a caBX is refused rather than updated: the tool writes new manifests only.
 */
import { buildManifestStore, type BuildInput, type Exclusion } from "./manifest";

export class PngError extends Error {}

const SIGNATURE = Uint8Array.of(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a);

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

/** PNG's CRC-32 (ISO 3309 / ITU-T V.42, PNG clause 5.5). */
export function crc32(...parts: Uint8Array[]): number {
  let c = 0xffffffff;
  for (const p of parts) for (let i = 0; i < p.length; i++) c = CRC_TABLE[(c ^ p[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export interface Chunk {
  type: string;
  /** Offset of the chunk's length field in the file. */
  start: number;
  /** Length field + type + data + CRC. */
  size: number;
  data: Uint8Array;
}

export function readChunks(png: Uint8Array): Chunk[] {
  if (png.length < 8 || SIGNATURE.some((b, i) => png[i] !== b)) throw new PngError("not a PNG (the signature differs)");
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength);
  const out: Chunk[] = [];
  let at = 8;
  while (at < png.length) {
    if (at + 12 > png.length) throw new PngError(`a chunk at ${at} runs past the file`);
    const len = view.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > png.length) throw new PngError(`a chunk at ${at} claims ${len} bytes the file does not have`);
    const typeBytes = png.subarray(at + 4, at + 8);
    const type = String.fromCharCode(...typeBytes);
    if (!/^[A-Za-z]{4}$/.test(type)) throw new PngError(`a chunk type ${JSON.stringify(type)} that is not four letters`);
    const data = png.subarray(at + 8, at + 8 + len);
    if (view.getUint32(at + 8 + len) !== crc32(typeBytes, data)) throw new PngError(`the ${type} chunk's CRC does not match`);
    out.push({ type, start: at, size: 12 + len, data });
    at += 12 + len;
  }
  if (out[0]?.type !== "IHDR") throw new PngError("IHDR is not the first chunk");
  if (out[out.length - 1]?.type !== "IEND") throw new PngError("IEND is not the last chunk");
  const cabx = out.filter((c) => c.type === "caBX");
  if (cabx.length > 1) throw new PngError("more than one caBX chunk");
  const firstIdat = out.findIndex((c) => c.type === "IDAT");
  if (firstIdat < 0) throw new PngError("no IDAT chunk");
  if (cabx.length && out.indexOf(cabx[0]) > firstIdat) throw new PngError("the caBX chunk comes after IDAT (C2PA 2.5 A.3.2 puts it before)");
  return out;
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  const t = new TextEncoder().encode(type);
  out.set(t, 4);
  out.set(data, 8);
  view.setUint32(8 + data.length, crc32(t, data));
  return out;
}

/** The PNG with a new manifest store in a caBX chunk right after IHDR, and the store's bytes. */
export function embedInPng(png: Uint8Array, input: Omit<BuildInput, "asset" | "exclusions">): { png: Uint8Array; store: Uint8Array; exclusion: Exclusion } {
  const chunks = readChunks(png);
  if (chunks.some((c) => c.type === "caBX")) throw new PngError("this PNG already carries a manifest (caBX); the tool writes new manifests only");
  const at = chunks[0].start + chunks[0].size; // after IHDR, so before every IDAT
  let length = 12;
  let store = buildManifestStore({ ...input, asset: png, exclusions: [{ start: at, length }] });
  for (let pass = 0; pass < 6 && 12 + store.length !== length; pass++) {
    length = 12 + store.length;
    store = buildManifestStore({ ...input, asset: png, exclusions: [{ start: at, length }] });
  }
  if (12 + store.length !== length) throw new PngError("the store's size did not settle");
  // The data hash covers `png` as it is; in the output the excluded range is exactly the chunk, so a validator hashing
  // the output without that range hashes the same bytes.
  const block = chunk("caBX", store);
  const out = new Uint8Array(png.length + block.length);
  out.set(png.subarray(0, at), 0);
  out.set(block, at);
  out.set(png.subarray(at), at + block.length);
  return { png: out, store, exclusion: { start: at, length } };
}

/** The manifest store a PNG carries, or null when it has none. */
export function storeInPng(png: Uint8Array): Uint8Array | null {
  const c = readChunks(png).find((x) => x.type === "caBX");
  return c ? c.data.slice() : null;
}
