/**
 * The C2PA tool's two actions, as the Validations page runs them (Round 86, batch 24, AI5; the owner's choice of
 * 2026-12-02): sign a file of the visitor's, and check one. Everything runs in the tab; nothing is uploaded or fetched.
 *
 * Signing makes a new ML-DSA-65 key and a self-signed C2PA signer certificate for the one file, builds and signs the
 * manifest, validates the result straight away, and overwrites the key's seed (the expanded keys are overwritten where
 * they are made): the tool keeps no copy, so the manifest names no person or organisation. A PNG or a JPEG gets the
 * store inside it (caBX, Appendix A.3.2; APP11, A.3.1), a .txt file at its end in variation selectors (A.8, which the
 * specification marks as under review); any other file gets a sidecar manifest store, a .c2pa file beside it.
 */
import { buildManifestStore, newUuidV4, validateManifestStore, type DigitalSourceType, type Validation } from "./manifest";
import { PngError, embedInPng, readChunks, storeInPng } from "./png";
import { JpegError, embedInJpeg, storeInJpeg } from "./jpeg";
import { embedInText, isUtf8, normalisedRemainder, storeInText } from "./text";
import { c2paSignerCertificate } from "./x509";
import { version } from "../../../package.json";

export const GENERATOR = { name: "QSH C2PA tool", version } as const;
export const SIGNER_NAME = "QSH C2PA tool, one-time signer";

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
export const isPng = (b: Uint8Array) => b.length >= 8 && PNG_SIGNATURE.every((x, i) => b[i] === x);
export const isJpeg = (b: Uint8Array) => b.length >= 4 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff;

export interface SignResult {
  kind: "embedded in the PNG (caBX)" | "embedded in the JPEG (APP11)" | "embedded at the end of the text (variation selectors)" | "sidecar (.c2pa)";
  output: Uint8Array;
  outputName: string;
  store: Uint8Array;
  manifestLabel: string;
  validation: Validation;
  ms: number;
}

function baseName(name: string): string {
  const i = name.lastIndexOf(".");
  return i > 0 ? name.slice(0, i) : name;
}

export function signFile(bytes: Uint8Array, fileName: string, digitalSourceType: DigitalSourceType, now = new Date()): SignResult {
  const t0 = performance.now();
  const seed = crypto.getRandomValues(new Uint8Array(32));
  try {
    const second = new Date(Math.floor(now.getTime() / 1000) * 1000);
    const certificate = c2paSignerCertificate({
      name: "ML-DSA-65",
      seed,
      commonName: SIGNER_NAME,
      notBefore: new Date(second.getTime() - 60_000),
      notAfter: new Date(second.getTime() + 365 * 86_400_000),
      serial: crypto.getRandomValues(new Uint8Array(16)),
    });
    const input = {
      digitalSourceType,
      signer: { name: "ML-DSA-65" as const, seed, certificate },
      generator: GENERATOR,
      manifestUuid: newUuidV4().toUpperCase(),
      instanceId: `xmp:iid:${newUuidV4()}`,
      // No dc:title: the file's name stays out of the manifest unless the visitor writes it in themselves.
    };
    let out: SignResult;
    if (isPng(bytes)) {
      const r = embedInPng(bytes, input);
      out = { kind: "embedded in the PNG (caBX)", output: r.png, outputName: `${baseName(fileName)}.c2pa.png`, store: r.store, manifestLabel: "",
              validation: validateManifestStore(r.store, r.png, now), ms: 0 };
    } else if (isJpeg(bytes)) {
      const r = embedInJpeg(bytes, input);
      out = { kind: "embedded in the JPEG (APP11)", output: r.jpeg, outputName: `${baseName(fileName)}.c2pa.jpg`, store: r.store, manifestLabel: "",
              validation: validateManifestStore(r.store, r.jpeg, now), ms: 0 };
    } else if (/\.txt$/i.test(fileName) && isUtf8(bytes)) {
      const r = embedInText(bytes, input);
      out = { kind: "embedded at the end of the text (variation selectors)", output: r.text, outputName: `${baseName(fileName)}.c2pa.txt`, store: r.store,
              manifestLabel: "", validation: validateManifestStore(r.store, r.text, now, { covered: normalisedRemainder }), ms: 0 };
    } else {
      const store = buildManifestStore({ ...input, asset: bytes });
      out = { kind: "sidecar (.c2pa)", output: store, outputName: `${baseName(fileName)}.c2pa`, store, manifestLabel: "",
              validation: validateManifestStore(store, bytes, now), ms: 0 };
    }
    out.manifestLabel = out.validation.manifestLabel ?? "";
    out.ms = performance.now() - t0;
    return out;
  } finally {
    seed.fill(0);
  }
}

export interface CheckResult {
  where: string;
  validation: Validation | null;
  problem?: string;
}

/** Check a file: the store inside a PNG or a JPEG, or a sidecar given beside any file. */
export function checkFile(bytes: Uint8Array, sidecar: Uint8Array | null, now = new Date()): CheckResult {
  if (sidecar) return { where: "the sidecar given", validation: validateManifestStore(sidecar, bytes, now) };
  if (isJpeg(bytes)) {
    try {
      const found = storeInJpeg(bytes);
      if (!found) return { where: "", validation: null, problem: "this JPEG has no C2PA APP11 segments, so it carries no C2PA manifest store" };
      return { where: "the JPEG's APP11 segments", validation: validateManifestStore(found.store, bytes, now) };
    } catch (e) {
      return { where: "", validation: null, problem: e instanceof JpegError ? e.message : String(e) };
    }
  }
  if (!isPng(bytes)) {
    if (isUtf8(bytes)) {
      const found = storeInText(bytes);
      if (found) return { where: "the wrapper at the end of the text", validation: validateManifestStore(found.store, bytes, now, { covered: normalisedRemainder }) };
    }
    return { where: "", validation: null, problem: "this file carries no manifest the tool can find inside it (PNG, JPEG or text), so its manifest would be in a sidecar (.c2pa); add one" };
  }
  try {
    readChunks(bytes);
    const store = storeInPng(bytes);
    if (!store) return { where: "", validation: null, problem: "this PNG has no caBX chunk, so it carries no C2PA manifest store" };
    return { where: "the PNG's caBX chunk", validation: validateManifestStore(store, bytes, now) };
  } catch (e) {
    return { where: "", validation: null, problem: e instanceof PngError ? e.message : String(e) };
  }
}

/** A small PNG drawn in the tab, for trying the tool without a file of one's own. */
export async function samplePng(): Promise<Uint8Array> {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 64;
  const g = c.getContext("2d")!;
  const grad = g.createLinearGradient(0, 0, 64, 64);
  grad.addColorStop(0, "#2a6df4");
  grad.addColorStop(1, "#18b67a");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  const blob = await new Promise<Blob | null>((res) => c.toBlob(res, "image/png"));
  if (!blob) throw new Error("this browser did not draw the sample");
  return new Uint8Array(await blob.arrayBuffer());
}
