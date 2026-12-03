/**
 * DER (ITU-T X.690) for the C2PA tool's signing certificate (Round 86, batch 24, AI5): a writer for the few types an
 * X.509 certificate needs, and a strict reader.
 *
 * The writer produces DER only: definite lengths in their shortest form, INTEGERs in their minimal two's complement,
 * BIT STRINGs of a named-bit list with the trailing zero bits removed (X.690 section 11.2.2), BOOLEAN TRUE as 0xff, and
 * UTCTime for dates before 2050 and GeneralizedTime from 2050 on (RFC 5280 section 4.1.2.5). Tags are single-byte (tag
 * numbers below 31), which is all a certificate uses.
 *
 * The reader refuses an indefinite length, a length not in its shortest form, a multi-byte tag, a length running past
 * its parent, and bytes left after the outer item; it hands back each item's bytes so a signature is checked over the
 * TBSCertificate exactly as it was signed.
 */

export class DerError extends Error {}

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

function lengthBytes(n: number): Uint8Array {
  if (n < 0x80) return Uint8Array.of(n);
  const bytes: number[] = [];
  for (let v = n; v > 0; v = Math.floor(v / 256)) bytes.unshift(v & 0xff);
  return Uint8Array.of(0x80 | bytes.length, ...bytes);
}

/** A TLV with a single-byte tag. */
export function tlv(tag: number, ...content: Uint8Array[]): Uint8Array {
  const body = concat(content);
  return concat([Uint8Array.of(tag), lengthBytes(body.length), body]);
}

export const sequence = (...items: Uint8Array[]) => tlv(0x30, ...items);
/** A SET OF, its elements in DER's order (ascending by their encodings, X.690 section 11.6). */
export function setOf(...items: Uint8Array[]): Uint8Array {
  const sorted = [...items].sort((a, b) => {
    const n = Math.min(a.length, b.length);
    for (let i = 0; i < n; i++) if (a[i] !== b[i]) return a[i] - b[i];
    return a.length - b.length;
  });
  return tlv(0x31, ...sorted);
}
export const nullValue = () => Uint8Array.of(0x05, 0x00);
export const boolean = (v: boolean) => Uint8Array.of(0x01, 0x01, v ? 0xff : 0x00);
export const octetString = (b: Uint8Array) => tlv(0x04, b);
export const printableString = (s: string) => {
  if (!/^[A-Za-z0-9 '()+,\-./:=?]*$/.test(s)) throw new DerError(`${JSON.stringify(s)} is not a PrintableString`);
  return tlv(0x13, new TextEncoder().encode(s));
};
export const utf8String = (s: string) => tlv(0x0c, new TextEncoder().encode(s));
/** [n] EXPLICIT: a constructed context-specific tag around the encoding. */
export const explicit = (n: number, inner: Uint8Array) => tlv(0xa0 | n, inner);

/** An INTEGER from a non-negative big-endian magnitude, in its minimal two's complement. */
export function integerFromMagnitude(mag: Uint8Array): Uint8Array {
  let i = 0;
  while (i < mag.length - 1 && mag[i] === 0) i++;
  let body: Uint8Array = mag.slice(i);
  if (body.length === 0) body = Uint8Array.of(0);
  if (body[0] & 0x80) body = concat([Uint8Array.of(0), body]);
  return tlv(0x02, body);
}

export function integer(n: number): Uint8Array {
  if (!Number.isSafeInteger(n) || n < 0) throw new DerError(`${n} is not a non-negative safe integer`);
  const bytes: number[] = [];
  for (let v = n; v > 0; v = Math.floor(v / 256)) bytes.unshift(v & 0xff);
  return integerFromMagnitude(Uint8Array.from(bytes.length ? bytes : [0]));
}

export function oid(dotted: string): Uint8Array {
  const arcs = dotted.split(".").map((x) => {
    if (!/^\d+$/.test(x)) throw new DerError(`${dotted} is not a dotted OID`);
    return BigInt(x);
  });
  if (arcs.length < 2 || arcs[0] > 2n || (arcs[0] < 2n && arcs[1] > 39n)) throw new DerError(`${dotted} is not a valid OID`);
  const out: number[] = [];
  const push = (v: bigint) => {
    const groups: number[] = [Number(v & 0x7fn)];
    for (v >>= 7n; v > 0n; v >>= 7n) groups.unshift(Number(v & 0x7fn) | 0x80);
    out.push(...groups);
  };
  push(arcs[0] * 40n + arcs[1]);
  for (const a of arcs.slice(2)) push(a);
  return tlv(0x06, Uint8Array.from(out));
}

/** A BIT STRING holding whole bytes (a key or a signature): no unused bits. */
export const bitStringBytes = (b: Uint8Array) => tlv(0x03, Uint8Array.of(0), b);

/** A named-bit-list BIT STRING (keyUsage): bit 0 is the most significant bit of the first byte; trailing zeros removed. */
export function namedBits(bits: number[]): Uint8Array {
  if (bits.length === 0) return tlv(0x03, Uint8Array.of(0));
  const top = Math.max(...bits);
  const bytes = new Uint8Array(Math.floor(top / 8) + 1);
  for (const b of bits) bytes[Math.floor(b / 8)] |= 0x80 >> (b % 8);
  const unused = 7 - (top % 8);
  return tlv(0x03, Uint8Array.of(unused), bytes);
}

const two = (n: number) => String(n).padStart(2, "0");
/** RFC 5280 section 4.1.2.5: UTCTime through 2049, GeneralizedTime from 2050, both in UTC to the second. */
export function time(d: Date): Uint8Array {
  if (Number.isNaN(d.getTime()) || d.getUTCMilliseconds() !== 0) throw new DerError("a certificate time is whole seconds");
  const y = d.getUTCFullYear();
  const rest = `${two(d.getUTCMonth() + 1)}${two(d.getUTCDate())}${two(d.getUTCHours())}${two(d.getUTCMinutes())}${two(d.getUTCSeconds())}Z`;
  if (y >= 1950 && y < 2050) return tlv(0x17, new TextEncoder().encode(`${two(y % 100)}${rest}`));
  return tlv(0x18, new TextEncoder().encode(`${String(y).padStart(4, "0")}${rest}`));
}

// ---- Reading ---------------------------------------------------------------------------------------------------------

export interface Tlv {
  tag: number;
  /** Offset of the tag byte in the buffer the item was read from. */
  start: number;
  /** The whole encoding: tag, length and content. */
  raw: Uint8Array;
  /** The content octets. */
  value: Uint8Array;
}

export function readTlv(buf: Uint8Array, at = 0, end = buf.length): Tlv {
  if (at + 2 > end) throw new DerError(`an item at ${at} runs past its end`);
  const tag = buf[at];
  if ((tag & 0x1f) === 0x1f) throw new DerError("a multi-byte tag, which a certificate does not use");
  let len = buf[at + 1];
  let p = at + 2;
  if (len === 0x80) throw new DerError("an indefinite length, which DER forbids");
  if (len & 0x80) {
    const n = len & 0x7f;
    if (n > 4) throw new DerError("a length of more than four bytes");
    if (p + n > end) throw new DerError(`the length of the item at ${at} runs past its end`);
    if (buf[p] === 0) throw new DerError("a length with a leading zero byte, which DER forbids");
    len = 0;
    for (let i = 0; i < n; i++) len = len * 256 + buf[p + i];
    if (len < 0x80) throw new DerError("a long-form length below 128, which DER forbids");
    p += n;
  }
  if (p + len > end) throw new DerError(`the item at ${at} claims ${len} bytes its parent does not have`);
  return { tag, start: at, raw: buf.subarray(at, p + len), value: buf.subarray(p, p + len) };
}

/** Read exactly one item filling `buf`. */
export function readOne(buf: Uint8Array): Tlv {
  const t = readTlv(buf, 0, buf.length);
  if (t.raw.length !== buf.length) throw new DerError(`${buf.length - t.raw.length} bytes left after the item`);
  return t;
}

/** The items inside a constructed item, in order; they must fill it exactly. */
export function children(t: Tlv): Tlv[] {
  if (!(t.tag & 0x20)) throw new DerError(`tag 0x${t.tag.toString(16)} is not constructed`);
  const out: Tlv[] = [];
  let at = 0;
  while (at < t.value.length) {
    const c = readTlv(t.value, at, t.value.length);
    out.push(c);
    at += c.raw.length;
  }
  return out;
}

export function expectTag(t: Tlv, tag: number, what: string): Tlv {
  if (t.tag !== tag) throw new DerError(`${what}: tag 0x${t.tag.toString(16)}, expected 0x${tag.toString(16)}`);
  return t;
}

export function readOid(t: Tlv): string {
  expectTag(t, 0x06, "an OBJECT IDENTIFIER");
  const v = t.value;
  if (v.length === 0 || (v[v.length - 1] & 0x80)) throw new DerError("a truncated OID");
  const arcs: bigint[] = [];
  let cur = 0n;
  for (let i = 0; i < v.length; i++) {
    if (cur === 0n && v[i] === 0x80) throw new DerError("an OID arc with a leading 0x80, which DER forbids");
    cur = (cur << 7n) | BigInt(v[i] & 0x7f);
    if (!(v[i] & 0x80)) {
      arcs.push(cur);
      cur = 0n;
    }
  }
  const first = arcs[0] < 40n ? 0n : arcs[0] < 80n ? 1n : 2n;
  return [first, arcs[0] - first * 40n, ...arcs.slice(1)].join(".");
}

/** An INTEGER's content as a big-endian magnitude, refusing a negative or a non-minimal encoding. */
export function readNonNegativeInteger(t: Tlv): Uint8Array {
  expectTag(t, 0x02, "an INTEGER");
  const v = t.value;
  if (v.length === 0) throw new DerError("an empty INTEGER");
  if (v.length > 1 && ((v[0] === 0 && !(v[1] & 0x80)) || (v[0] === 0xff && (v[1] & 0x80)))) throw new DerError("an INTEGER not in its minimal form");
  if (v[0] & 0x80) throw new DerError("a negative INTEGER");
  return v[0] === 0 && v.length > 1 ? v.slice(1) : v.slice();
}

export function readSmallInteger(t: Tlv): number {
  const m = readNonNegativeInteger(t);
  if (m.length > 6) throw new DerError("an INTEGER too large for this field");
  let n = 0;
  for (const b of m) n = n * 256 + b;
  return n;
}

export function readBoolean(t: Tlv): boolean {
  expectTag(t, 0x01, "a BOOLEAN");
  if (t.value.length !== 1 || (t.value[0] !== 0 && t.value[0] !== 0xff)) throw new DerError("a BOOLEAN that is not DER (0x00 or 0xff)");
  return t.value[0] === 0xff;
}

/** A BIT STRING of whole bytes (unused bits 0). */
export function readBitStringBytes(t: Tlv): Uint8Array {
  expectTag(t, 0x03, "a BIT STRING");
  if (t.value.length === 0 || t.value[0] !== 0) throw new DerError("a key or signature BIT STRING must have no unused bits");
  return t.value.slice(1);
}

/** A named-bit-list BIT STRING as the list of bits set, refusing trailing zero bits (DER). */
export function readNamedBits(t: Tlv): number[] {
  expectTag(t, 0x03, "a BIT STRING");
  const unused = t.value[0];
  const bytes = t.value.subarray(1);
  if (unused > 7 || (bytes.length === 0 && unused !== 0)) throw new DerError("a malformed BIT STRING");
  const bits: number[] = [];
  for (let i = 0; i < bytes.length * 8 - unused; i++) if (bytes[i >> 3] & (0x80 >> (i & 7))) bits.push(i);
  if (bytes.length > 0) {
    const last = bytes.length * 8 - unused - 1;
    if (!(bytes[last >> 3] & (0x80 >> (last & 7)))) throw new DerError("a named-bit list with trailing zero bits, which DER forbids");
    if (bytes[bytes.length - 1] & ((1 << unused) - 1)) throw new DerError("unused bits that are not zero");
  }
  return bits;
}

export function readTime(t: Tlv): Date {
  const s = new TextDecoder().decode(t.value);
  let m: RegExpMatchArray | null;
  if (t.tag === 0x17 && (m = s.match(/^(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})Z$/))) {
    const yy = Number(m[1]);
    return new Date(Date.UTC(yy >= 50 ? 1900 + yy : 2000 + yy, Number(m[2]) - 1, Number(m[3]), Number(m[4]), Number(m[5]), Number(m[6])));
  }
  if (t.tag === 0x18 && (m = s.match(/^(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})Z$/))) {
    return new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]), Number(m[5]), Number(m[6])));
  }
  throw new DerError(`a time that is not RFC 5280's UTCTime or GeneralizedTime: ${JSON.stringify(s)}`);
}
