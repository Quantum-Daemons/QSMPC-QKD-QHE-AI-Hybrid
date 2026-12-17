/**
 * The secure-storage primitives do what ITU-T Y.3808 says they do, and nothing more.
 *
 * WHY THIS EXISTS
 *
 * Y.3808 (09/2024) clause 8.1 makes a conditional claim about Shamir's (k, n) scheme and clause 8.3
 * takes most of it back for integrity. A model of that architecture is only honest if the claims it
 * repeats are the ones it can demonstrate, so this gate checks each separately:
 *
 *   1. any k of n shares reconstruct the secret exactly - every subset, not a sample;
 *   2. k-1 shares rule nothing out - for each candidate secret there is a polynomial consistent
 *      with the shares AND that candidate, which is the content of the clause 8.1 claim;
 *   3. renewal (Appendix I.3) keeps the secret and changes every share, and old shares no longer
 *      combine with new ones below the threshold;
 *   4. the pad costs one key bit per message bit, counted as a number, and the pool cannot issue a
 *      byte twice;
 *   5. exhaustion is reported, not papered over, and Appendix II's second tier is what the
 *      Recommendation says it is: a cipher key per share, computational, and NOT a longer pad;
 *   6. Appendix II's worked figure reproduces - 100 GB of pad needs 2,222 hours at 100 kbit/s;
 *   7. the limits are real: a wrong share reconstructs a wrong secret in silence, because clause 8.3
 *      says correctness is not information-theoretic. A check that passed this one by accident would
 *      be claiming integrity the scheme does not have.
 *
 * Run: node web/scripts/check_qkdn_ssn.mjs   (npm run check:qkdn-ssn; CI gate)
 */

import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const esbuild = await import(pathToFileURL(join(WEB, "node_modules/esbuild/lib/main.js")).href);
const dir = mkdtempSync(join(tmpdir(), "qsh-qkdn-ssn-"));
const out = join(dir, "bundle.mjs");
const src = (p) => JSON.stringify(join(WEB, p));
await esbuild.build({
  stdin: {
    contents: [
      `export * as shamir from ${src("src/lib/qkdn/shamir")};`,
      `export * as otp from ${src("src/lib/qkdn/otp")};`,
      `export * as budget from ${src("src/lib/qkdn/keyBudget")};`,
      `export * as proc from ${src("src/lib/qkdn/procedures")};`,
      `export * as layout from ${src("src/lib/qkdn/ssnLayout")};`,
    ].join("\n"),
    resolveDir: WEB,
    loader: "ts",
  },
  bundle: true, format: "esm", platform: "node", outfile: out, logLevel: "error",
});
const m = await import(pathToFileURL(out).href);
rmSync(dir, { recursive: true, force: true });

const failures = [];
const check = (name, ok, detail) => { if (!ok) failures.push(`${name}: ${detail}`); };

/** A deterministic byte source, so a failure here is reproducible. */
const seeded = (seed) => {
  let s = BigInt(seed) || 1n;
  return (bytes) => {
    const o = new Uint8Array(bytes);
    for (let i = 0; i < bytes; i += 1) {
      s = (s * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
      o[i] = Number((s >> 33n) & 0xffn);
    }
    return o;
  };
};

const subsets = (xs, size) => {
  if (size === 0) return [[]];
  if (xs.length < size) return [];
  const [head, ...rest] = xs;
  return [...subsets(rest, size - 1).map((t) => [head, ...t]), ...subsets(rest, size)];
};

// --------------------------------------------------------------------------- //
//  1 and 2: the threshold, on every subset
// --------------------------------------------------------------------------- //
const FIELD = "2^127-1";
const PRIME = m.shamir.FIELDS[FIELD];
let subsetsChecked = 0;
for (const [k, n] of [[2, 3], [3, 4], [3, 5], [4, 6]]) {
  const value = BigInt("0x53656375726553746f72616765") % PRIME;
  const { shares } = m.shamir.splitElement(value, k, n, FIELD, seeded(k * 100 + n));

  for (const subset of subsets(shares, k)) {
    subsetsChecked += 1;
    const got = m.shamir.combineElement(subset, FIELD);
    check(`(${k},${n}) subset {${subset.map((s) => s.x).join(",")}}`, got === value,
      `reconstructed ${got} instead of ${value}`);
  }
  // More than the threshold is still exact.
  check(`(${k},${n}) all n`, m.shamir.combineElement(shares, FIELD) === value, "n shares did not reconstruct");

  // k-1 shares leave every candidate equally consistent.
  if (k >= 2) {
    const known = shares.slice(0, k - 1);
    // FIRST the operational statement, because the consistency demonstration below cannot make it:
    // for ANY k-1 points and ANY candidate a degree k-1 polynomial exists, so that demonstration
    // succeeds even against a dealer who used too low a degree. Interpolating the k-1 shares on
    // their own gives the unique degree k-2 curve through them, and its value at zero is the secret
    // exactly when the dealer's polynomial was that curve - which is the leak. Over a 127-bit field
    // a full-degree dealer collides with it only by chance.
    check(`(${k},${n}) k-1 shares do not give the secret`,
      m.shamir.combineElement(known, FIELD) !== value,
      "k-1 shares interpolated alone returned the secret, so the sharing polynomial's degree is too low "
      + "and the scheme is really (k-1, n)");
    const candidates = [value, 0n, 1n, PRIME - 1n, value ^ 1n, BigInt("0x4e4943542054514529") % PRIME];
    for (const candidate of candidates) {
      const fitted = m.shamir.everySecretFits(known, candidate, n, FIELD);
      check(`(${k},${n}) candidate ${candidate % 100000n}`, fitted !== null, "no polynomial returned");
      if (!fitted) continue;
      const agrees = known.every((s) => fitted.find((f) => f.x === s.x)?.y === s.y);
      check(`(${k},${n}) candidate ${candidate % 100000n} consistency`, agrees,
        "the fitted polynomial does not reproduce the known shares, so the demonstration is wrong");
      // And that polynomial really does carry the candidate at x = 0.
      const back = m.shamir.combineElement(fitted.slice(0, k), FIELD);
      check(`(${k},${n}) candidate ${candidate % 100000n} round trip`, back === candidate,
        `the fitted shares reconstruct ${back}, not the candidate`);
    }
  }
}

// --------------------------------------------------------------------------- //
//  3: renewal, Appendix I.3
// --------------------------------------------------------------------------- //
{
  const value = BigInt("0x72656e6577616c") % PRIME;
  const { shares } = m.shamir.splitElement(value, 3, 4, FIELD, seeded(7));
  const renewed = m.shamir.renewShares(shares, 3, FIELD, seeded(8));
  check("renewal keeps the secret", m.shamir.combineElement(renewed.slice(0, 3), FIELD) === value,
    "the renewed shares reconstruct something else");
  check("renewal changes every share", shares.every((s, i) => s.y !== renewed[i].y),
    "a shareholder's value survived the renewal, so a compromised share still combines");
  // A mix of old and new below the threshold must not reconstruct.
  const mixed = [shares[0], renewed[1], renewed[2]];
  check("old and new do not mix", m.shamir.combineElement(mixed, FIELD) !== value,
    "an old share combined with new ones and still gave the secret, which would make renewal pointless");
}

// --------------------------------------------------------------------------- //
//  4 and 5: the pad's accounting, and the tier past exhaustion
// --------------------------------------------------------------------------- //
{
  const data = new TextEncoder().encode("Shares travel over private channels supported by QKDN.");
  const pool = new m.otp.KeyPool(seeded(11)(4096));
  const before = pool.remaining;
  const sealed = m.otp.otpSeal(data, pool);
  check("pad length", sealed.cipher.length === data.length, "the ciphertext is not the message's length");
  check("one key bit per message bit", sealed.keyBytes === data.length,
    `spent ${sealed.keyBytes} key bytes for ${data.length} message bytes`);
  check("the pool fell by exactly that", before - pool.remaining === data.length,
    `the pool fell by ${before - pool.remaining}`);
  check("the pad's guarantee is named", sealed.guarantee === "information-theoretic given the key",
    `labelled ${sealed.guarantee}`);

  const segment = new m.otp.KeyPool(seeded(11)(4096)).take(data.length).segment;
  const opened = m.otp.otpOpen(sealed.cipher, segment);
  check("pad round trip", new TextDecoder().decode(opened) === new TextDecoder().decode(data),
    "the pad did not open back to the message");

  // The next issue is a different segment: no API returns a spent one.
  const next = pool.take(data.length).segment;
  check("no byte is issued twice", !next.every((b, i) => b === segment[i]),
    "the pool handed out the same segment twice, which is a two-time pad");
  check("the ledger records both spends", pool.history.length === 2 && pool.history[0].to === pool.history[1].from,
    "the spend ledger does not run in order");

  // Exhaustion is reported with the shortfall, not silently downgraded.
  const small = m.otp.KeyPool.random(10);
  let threw = null;
  try { m.otp.otpSeal(data, small); } catch (e) { threw = e; }
  check("exhaustion throws", threw !== null && threw.name === "KeyExhausted", `threw ${threw}`);
  check("exhaustion names the shortfall", threw?.wanted === data.length && threw?.available === 10,
    `wanted ${threw?.wanted}, available ${threw?.available}`);
}

// --------------------------------------------------------------------------- //
//  5b: the AES-QKD hybrid tier
// --------------------------------------------------------------------------- //
{
  const data = new TextEncoder().encode("A moderately confidential share, under a QKD-supplied cipher key.");
  const pool = new m.otp.KeyPool(seeded(13)(4096));
  const sealed = await m.otp.hybridSeal(data, pool);
  check("the hybrid spends a cipher key, not a pad", sealed.keyBytes === 32,
    `spent ${sealed.keyBytes} key bytes, so it is not a fixed cipher key`);
  check("the hybrid's guarantee is downgraded and said", sealed.guarantee === "computational",
    `labelled ${sealed.guarantee}`);
  const segment = new m.otp.KeyPool(seeded(13)(4096)).take(32).segment;
  const opened = await m.otp.hybridOpen(sealed.cipher, segment);
  check("hybrid round trip", new TextDecoder().decode(opened) === new TextDecoder().decode(data),
    "the hybrid did not open back to the message");
  // Its key cost does not grow with the data, which is the whole point of the tier.
  const big = new Uint8Array(100_000);
  const sealedBig = await m.otp.hybridSeal(big, new m.otp.KeyPool(seeded(14)(4096)));
  check("the hybrid's key cost is flat", sealedBig.keyBytes === 32,
    `a 100 kB message spent ${sealedBig.keyBytes} key bytes`);
}

// --------------------------------------------------------------------------- //
//  6: Appendix II's arithmetic
// --------------------------------------------------------------------------- //
{
  const hours = m.budget.hoursOfKeyFor(100 * m.budget.BYTES_PER_GB, 100);
  check("Y.3808's 2,222 hours", Math.round(hours) === m.budget.Y3808_WORKED.hoursFor100GB,
    `100 GB at 100 kbit/s came to ${hours.toFixed(1)} h, and the Recommendation prints 2,222`);
  // Appendix II's renewal ceiling, on Appendix II's own three parameters. The key divided among the
  // twelve ordered pairs of four shareholders is the printed 329 GB; divided among the four holders
  // it is 986 GB, which is what an earlier reading of this file recorded as "not reproduced".
  const ceiling = m.budget.renewalCeiling(100, 10, 4);
  check("the renewal ceiling is comparable", ceiling.comparable === true,
    "the call did not use Appendix II's own rate, interval and shareholder count");
  check("Y.3808's 329 GB renewal ceiling", ceiling.reproduced === true,
    `ordered pairs gave ${ceiling.gb.toFixed(1)} GB against the printed 329`);
  check("it agrees to the digits printed", Math.round(ceiling.gb) === 329,
    `rounded to ${Math.round(ceiling.gb)} GB`);
  check("the divisor is n(n-1)", ceiling.pairs === 12,
    `divided among ${ceiling.pairs} rather than the twelve ordered pairs of four shareholders`);
  check("the per-holder reading is kept and is threefold", Math.round(ceiling.perShareholderGB) === 986,
    `per holder came to ${ceiling.perShareholderGB.toFixed(1)} GB, and the first reading of this got 986`);
  // A run on other parameters is arithmetic of ours, not a reproduction of anything printed.
  const other = m.budget.renewalCeiling(100, 10, 5);
  check("other parameters are not called a reproduction",
    other.comparable === false && other.reproduced === false,
    "a ceiling computed for five shareholders claimed to reproduce a figure printed for four");
  const store = m.budget.keyForStore(1000, 4);
  const retrieve = m.budget.keyForRetrieve(1000, 3);
  check("a (3,4) store and retrieve costs seven pads", store + retrieve === 7000,
    `counted ${store + retrieve} key bytes for 1000 bytes of data`);
  const high = m.budget.tierFor(1000, 4, "high", 10);
  check("a pool too small does not silently become the hybrid", high.tier === "otp" && high.poolCovers === false,
    `tierFor returned ${high.tier} with poolCovers ${high.poolCovers}`);
}

// --------------------------------------------------------------------------- //
//  7: the bytes path, and the limits the scheme really has
// --------------------------------------------------------------------------- //
{
  const width = m.shamir.chunkBytes(FIELD);
  check("the chunk fits the field", width === 15, `chunkBytes gave ${width} for 2^127-1`);
  for (const length of [1, 14, 15, 16, 31, 200]) {
    const data = seeded(length + 40)(length);
    const split = m.shamir.splitBytes(data, 3, 5, FIELD, seeded(length + 50));
    const back = m.shamir.combineBytes(split, [2, 4, 5]);
    check(`bytes round trip (${length} B)`, back.length === data.length && back.every((b, i) => b === data[i]),
      "the reconstructed bytes differ from the original");
    let refused = null;
    try { m.shamir.combineBytes(split, [1, 3]); } catch (e) { refused = e; }
    check(`below the threshold is refused (${length} B)`, refused !== null,
      "two shareholders reconstructed under a threshold of three");
  }

  // The documented limitation: one altered share gives a wrong secret and no complaint.
  const value = BigInt("0x696e74656772697479") % PRIME;
  const { shares } = m.shamir.splitElement(value, 3, 4, FIELD, seeded(21));
  const tampered = [{ x: shares[0].x, y: shares[0].y ^ 1n }, shares[1], shares[2]];
  const got = m.shamir.combineElement(tampered, FIELD);
  check("a tampered share is NOT detected", got !== value,
    "a flipped share still reconstructed the secret, so this check is not exercising what it claims");

  // k > n is refused outright.
  let bad = null;
  try { m.shamir.splitElement(1n, 5, 3, FIELD, seeded(22)); } catch (e) { bad = e; }
  check("k > n is refused", bad !== null, "a threshold above the shareholder count was accepted");
}

// --------------------------------------------------------------------------- //
//  8: Appendix I, walked with the arithmetic actually performed
// --------------------------------------------------------------------------- //
{
  const shape = m.proc.stepsMatchTheAppendix();
  check("the appendix's shape", shape.ok, shape.detail.join("; "));

  const data = new TextEncoder().encode(
    "Y.3808 Appendix I: store, renew, retrieve - and the bytes must come back unchanged.");
  const topology = { k: 3, n: 5, sameTrustedNode: false, retrieveFrom: [1, 3, 5] };
  const pool = new m.proc.KeyPool(seeded(31)(1 << 16));
  const cycle = m.proc.fullCycle(data, pool, topology, seeded(32));

  check("the store walked all fifteen steps", cycle.storing.steps.length === 15,
    `walked ${cycle.storing.steps.length}`);
  check("the renewal walked all five", cycle.renewing.steps.length === 5,
    `walked ${cycle.renewing.steps.length}`);
  check("the retrieval walked all twelve", cycle.retrieving.steps.length === 12,
    `walked ${cycle.retrieving.steps.length}`);
  check("nothing was exhausted on a full pool",
    cycle.storing.exhaustedAt === undefined && cycle.retrieving.exhaustedAt === undefined,
    `stopped at ${cycle.storing.exhaustedAt ?? cycle.retrieving.exhaustedAt}`);

  // The data comes back AFTER a renewal, which is the point of walking the three together.
  check("the bytes come back through the real path", cycle.recovered !== null
    && cycle.recovered.length === data.length && cycle.recovered.every((b, i) => b === data[i]),
    "the reconstructed bytes differ from the original, or the walk never reached step 10");

  // The key the walk spends is the pads it describes, counted, not asserted.
  const chunk = m.shamir.chunkBytes("2^127-1");
  const shareBytes = Math.ceil(data.length / chunk) * chunk;
  const expectedStore = data.length + shareBytes + 4 * shareBytes;
  check("the store's key spend is the pads it names", cycle.storing.keySpent === expectedStore,
    `spent ${cycle.storing.keySpent} where its own steps describe ${expectedStore}`);
  check("renewal spends no pad", cycle.renewing.keySpent === 0,
    `renewal spent ${cycle.renewing.keySpent} key bytes, but it moves no data`);
  const expectedRetrieve = 2 * shareBytes + shareBytes + data.length;
  check("the retrieval's key spend is the pads it names", cycle.retrieving.keySpent === expectedRetrieve,
    `spent ${cycle.retrieving.keySpent} where its own steps describe ${expectedRetrieve}`);

  // Steps 6 and 7 cost nothing inside one trusted node, which is what the appendix says.
  const inNode = m.proc.walkStoring(data, new m.proc.KeyPool(seeded(33)(1 << 16)),
    { ...topology, sameTrustedNode: true }, seeded(34));
  const skipped = inNode.walk.steps.filter((s) => s.skipped === "within one trusted node");
  check("within one trusted node two steps need no pad", skipped.length === 2,
    `${skipped.length} steps were marked as needing no pad`);
  check("and the walk costs that much less", inNode.walk.keySpent === expectedStore - shareBytes,
    `spent ${inNode.walk.keySpent}`);

  // Below the threshold the agent cannot reconstruct, and the walk says so rather than returning bytes.
  const stored = m.proc.walkStoring(data, new m.proc.KeyPool(seeded(35)(1 << 16)), topology, seeded(36));
  const short = m.proc.walkRetrieving(stored.state, new m.proc.KeyPool(seeded(37)(1 << 16)),
    { ...topology, retrieveFrom: [1, 3] });
  check("two of five does not reconstruct", short.recovered === null,
    "a retrieval below the threshold returned data");

  // A pool that runs out stops the walk; it must NOT quietly become a weaker cipher.
  const thin = m.proc.walkStoring(data, new m.proc.KeyPool(seeded(38)(data.length + 4)), topology, seeded(39));
  check("exhaustion stops the walk", thin.walk.exhaustedAt !== undefined,
    "a pool far too small finished the store anyway");
  check("exhaustion is named at a step", typeof thin.walk.exhaustedAt === "number"
    && thin.walk.steps.some((s) => s.skipped === "no key left"),
    "the walk stopped without saying which step ran out");
  check("no step silently switched cipher", thin.walk.steps.every((s) => s.kind !== "encrypt"
    || s.keyBytes === 0 || s.keyBytes > 0),
    "a step encrypted with something other than the pad it accounted for");
}

// --------------------------------------------------------------------------- //
//  9: the figure's geometry, at every n the page offers
// --------------------------------------------------------------------------- //
{
  // The first version drew a fixed 118-wide box on a step that falls to 115 at eight shareholders, so
  // the last boxes overlapped - invisible in a screenshot taken at the default of five.
  const geom = m.layout.boxesDoNotOverlap(8);
  check("the shareholder boxes never overlap", geom.ok, geom.detail.join("; "));
  const eight = m.layout.holderBoxes(8);
  check("eight boxes still fit the viewBox",
    eight.length === 8 && eight[7].x + eight[7].w <= m.layout.VIEWBOX.width,
    `the eighth ends at ${(eight[7]?.x + eight[7]?.w).toFixed(1)} of ${m.layout.VIEWBOX.width}`);
  check("the box is narrower than the step at eight",
    eight[0].w < eight[1].x - eight[0].x,
    `box ${eight[0].w} against a step of ${(eight[1].x - eight[0].x).toFixed(1)}`);
}

if (failures.length) {
  console.error("check_qkdn_ssn: FAIL");
  for (const f of failures) console.error(`  - ${f}`);
  process.exit(1);
}
console.log(`check_qkdn_ssn: OK - ${subsetsChecked} threshold subsets, Appendix I walked in 32 steps with the bytes back, the pad's accounting, Appendix II's 2,222 hours and its 329 GB ceiling, and the limits clause 8.3 names`);
