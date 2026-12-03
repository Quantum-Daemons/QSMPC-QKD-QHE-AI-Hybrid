/**
 * CBOR (RFC 8949) for the C2PA tool (Round 86, batch 24, AI5; the owner's choice of 2026-12-02): an encoder that writes
 * only the core deterministic encoding of section 4.2.1, and a decoder that refuses what a C2PA or COSE reader has no
 * business accepting.
 *
 * The encoder writes every argument in its shortest form, never an indefinite length, and a map's keys in the bytewise
 * lexicographic order of their own encodings. That is the encoding RFC 9679's COSE Key thumbprint hashes and C2PA's
 * claims are written in, so two encoders that follow it write the same bytes for the same value.
 *
 * The decoder reads well-formed CBOR and, with `deterministic`, refuses anything the encoder would not have written:
 * an argument longer than it needs to be, map keys out of order. Whatever the mode it refuses an indefinite length, a
 * duplicate map key, a declared length the input cannot hold (checked before anything is allocated, so a header claiming
 * four billion items cannot make the tab allocate them), nesting deeper than `maxDepth`, a reserved additional
 * information, and bytes left over after the item. Map keys are integers or text, which is all COSE and C2PA use.
 *
 * Floats decode (half, single and double) but are not written, and the deterministic mode refuses them: nothing this
 * tool writes carries one.
 */

export type CborKey = number | string;
export type CborValue =
  | number
  | string
  | Uint8Array
  | boolean
  | null
  | undefined
  | CborValue[]
  | Map<CborKey, CborValue>
  | CborTag;

/** A tagged item (major type 6). COSE_Sign1 is tag 18. */
export class CborTag {
  constructor(readonly tag: number, readonly value: CborValue) {}
}

export class CborError extends Error {}

const MAX_SAFE = Number.MAX_SAFE_INTEGER;

function head(major: number, arg: number): Uint8Array {
  if (!Number.isSafeInteger(arg) || arg < 0) throw new CborError(`argument ${arg} is not a non-negative safe integer`);
  const m = major << 5;
  if (arg < 24) return Uint8Array.of(m | arg);
  if (arg < 0x100) return Uint8Array.of(m | 24, arg);
  if (arg < 0x10000) return Uint8Array.of(m | 25, arg >> 8, arg & 0xff);
  if (arg < 0x100000000) return Uint8Array.of(m | 26, (arg >>> 24) & 0xff, (arg >>> 16) & 0xff, (arg >>> 8) & 0xff, arg & 0xff);
  const out = new Uint8Array(9);
  out[0] = m | 27;
  let v = BigInt(arg);
  for (let i = 8; i >= 1; i--) {
    out[i] = Number(v & 0xffn);
    v >>= 8n;
  }
  return out;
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

/** Bytewise lexicographic order, then shorter first: RFC 8949 section 4.2.1's order for map keys. */
export function compareBytes(a: Uint8Array, b: Uint8Array): number {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return a[i] - b[i];
  return a.length - b.length;
}

const utf8 = new TextEncoder();
const utf8Strict = new TextDecoder("utf-8", { fatal: true });

/** The core deterministic encoding of `value`. */
export function encode(value: CborValue): Uint8Array {
  return concat(encodeParts(value, 0));
}

function encodeParts(value: CborValue, depth: number): Uint8Array[] {
  if (depth > 64) throw new CborError("nesting deeper than 64");
  if (value === false) return [Uint8Array.of(0xf4)];
  if (value === true) return [Uint8Array.of(0xf5)];
  if (value === null) return [Uint8Array.of(0xf6)];
  if (value === undefined) return [Uint8Array.of(0xf7)];
  if (typeof value === "number") {
    if (!Number.isSafeInteger(value)) throw new CborError(`${value} is not a safe integer; this encoder writes no floats`);
    return [value >= 0 ? head(0, value) : head(1, -1 - value)];
  }
  if (typeof value === "string") {
    const b = utf8.encode(value);
    return [head(3, b.length), b];
  }
  if (value instanceof Uint8Array) return [head(2, value.length), value];
  if (Array.isArray(value)) {
    const parts: Uint8Array[] = [head(4, value.length)];
    for (const v of value) parts.push(...encodeParts(v, depth + 1));
    return parts;
  }
  if (value instanceof Map) {
    const entries = [...value.entries()].map(([k, v]) => ({ k: encode(k), v: concat(encodeParts(v, depth + 1)) }));
    entries.sort((a, b) => compareBytes(a.k, b.k));
    for (let i = 1; i < entries.length; i++) {
      if (compareBytes(entries[i - 1].k, entries[i].k) === 0) throw new CborError("duplicate map key");
    }
    const parts: Uint8Array[] = [head(5, entries.length)];
    for (const e of entries) parts.push(e.k, e.v);
    return parts;
  }
  if (value instanceof CborTag) return [head(6, value.tag), ...encodeParts(value.value, depth + 1)];
  throw new CborError(`cannot encode a value of type ${typeof value}`);
}

export interface DecodeOptions {
  /** Refuse any encoding the core deterministic rules would not produce (section 4.2.1). Default false. */
  deterministic?: boolean;
  /** Deepest nesting accepted. Default 32. */
  maxDepth?: number;
}

/** Decode exactly one item; anything after it is an error. */
export function decode(bytes: Uint8Array, opts: DecodeOptions = {}): CborValue {
  const r = new Reader(bytes, opts.deterministic === true, opts.maxDepth ?? 32);
  const v = r.item(0);
  if (r.at !== bytes.length) throw new CborError(`${bytes.length - r.at} bytes left after the item`);
  return v;
}

/** Decode one item from the start of `bytes` and say where it ended (a JUMBF box can carry CBOR then padding). */
export function decodePrefix(bytes: Uint8Array, opts: DecodeOptions = {}): { value: CborValue; length: number } {
  const r = new Reader(bytes, opts.deterministic === true, opts.maxDepth ?? 32);
  const value = r.item(0);
  return { value, length: r.at };
}

class Reader {
  at = 0;
  constructor(readonly b: Uint8Array, readonly det: boolean, readonly maxDepth: number) {}

  private need(n: number): void {
    if (n < 0 || this.at + n > this.b.length) throw new CborError(`the input ends inside an item (at byte ${this.at}, needs ${n} more)`);
  }

  private byte(): number {
    this.need(1);
    return this.b[this.at++];
  }

  /** The argument of a head whose low five bits are `ai`, refusing a non-shortest form when deterministic. */
  private arg(ai: number): number {
    if (ai < 24) return ai;
    if (ai === 24) {
      const v = this.byte();
      if (this.det && v < 24) throw new CborError("an argument below 24 written in one extra byte");
      return v;
    }
    if (ai === 25) {
      this.need(2);
      const v = (this.b[this.at] << 8) | this.b[this.at + 1];
      this.at += 2;
      if (this.det && v < 0x100) throw new CborError("an argument written in two bytes that fits in one");
      return v;
    }
    if (ai === 26) {
      this.need(4);
      const v = ((this.b[this.at] << 24) >>> 0) + (this.b[this.at + 1] << 16) + (this.b[this.at + 2] << 8) + this.b[this.at + 3];
      this.at += 4;
      if (this.det && v < 0x10000) throw new CborError("an argument written in four bytes that fits in two");
      return v;
    }
    if (ai === 27) {
      this.need(8);
      let v = 0n;
      for (let i = 0; i < 8; i++) v = (v << 8n) | BigInt(this.b[this.at + i]);
      this.at += 8;
      if (v > BigInt(MAX_SAFE)) throw new CborError("an argument above 2^53 - 1, which this reader does not take");
      if (this.det && v < 0x100000000n) throw new CborError("an argument written in eight bytes that fits in four");
      return Number(v);
    }
    if (ai === 31) throw new CborError("an indefinite length, which neither COSE nor C2PA uses");
    throw new CborError(`reserved additional information ${ai}`);
  }

  item(depth: number): CborValue {
    if (depth > this.maxDepth) throw new CborError(`nesting deeper than ${this.maxDepth}`);
    const ib = this.byte();
    const major = ib >> 5;
    const ai = ib & 0x1f;
    switch (major) {
      case 0:
        return this.arg(ai);
      case 1:
        return -1 - this.arg(ai);
      case 2: {
        const n = this.arg(ai);
        this.need(n);
        const out = this.b.slice(this.at, this.at + n);
        this.at += n;
        return out;
      }
      case 3: {
        const n = this.arg(ai);
        this.need(n);
        let s: string;
        try {
          s = utf8Strict.decode(this.b.subarray(this.at, this.at + n));
        } catch {
          throw new CborError("a text string that is not valid UTF-8");
        }
        this.at += n;
        return s;
      }
      case 4: {
        const n = this.arg(ai);
        this.need(n); // every item takes at least one byte, so n items need at least n bytes
        const out: CborValue[] = [];
        for (let i = 0; i < n; i++) out.push(this.item(depth + 1));
        return out;
      }
      case 5: {
        const n = this.arg(ai);
        this.need(2 * n);
        const out = new Map<CborKey, CborValue>();
        let prev: Uint8Array | null = null;
        for (let i = 0; i < n; i++) {
          const kStart = this.at;
          const k = this.item(depth + 1);
          const kBytes = this.b.subarray(kStart, this.at);
          if (typeof k !== "number" && typeof k !== "string") throw new CborError("a map key that is neither an integer nor text");
          if (out.has(k)) throw new CborError(`duplicate map key ${JSON.stringify(k)}`);
          if (this.det && prev !== null && compareBytes(prev, kBytes) >= 0) throw new CborError("map keys out of deterministic order");
          prev = kBytes;
          out.set(k, this.item(depth + 1));
        }
        return out;
      }
      case 6: {
        const tag = this.arg(ai);
        return new CborTag(tag, this.item(depth + 1));
      }
      default: {
        if (ai === 20) return false;
        if (ai === 21) return true;
        if (ai === 22) return null;
        if (ai === 23) return undefined;
        if (ai === 24) {
          const v = this.byte();
          throw new CborError(v < 32 ? `simple value ${v} written in two bytes, which is not well-formed` : `simple value ${v}, which COSE and C2PA do not use`);
        }
        if (ai === 25 || ai === 26 || ai === 27) return this.float(ai);
        if (ai === 31) throw new CborError("a break code outside an indefinite-length item");
        throw new CborError(`simple value ${ai}, which COSE and C2PA do not use`);
      }
    }
  }

  private float(ai: number): number {
    if (this.det) throw new CborError("a float, which the deterministic writer here never writes");
    const n = ai === 25 ? 2 : ai === 26 ? 4 : 8;
    this.need(n);
    const view = new DataView(this.b.buffer, this.b.byteOffset + this.at, n);
    this.at += n;
    if (n === 8) return view.getFloat64(0);
    if (n === 4) return view.getFloat32(0);
    const h = view.getUint16(0);
    const sign = h & 0x8000 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x3ff;
    if (exp === 0) return sign * frac * 2 ** -24;
    if (exp === 31) return frac ? NaN : sign * Infinity;
    return sign * (1 + frac / 1024) * 2 ** (exp - 15);
  }
}
