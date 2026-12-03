/**
 * The regulatory clock as a feed (Round 86, batch 24, N1; the owner's choices of 2026-12-03): an Atom feed (RFC 4287) and
 * a JSON Feed 1.1 that the build writes to /feeds/ from CLOCK, so a reader can follow the rows without visiting the page.
 * They are static files: serving them fetches nothing and counts no one.
 *
 * One entry per row, updated on the row's `changed` day, so a reader is told when a row changed (its sources included).
 * The ids are tag URIs (RFC 4151) under the organisation's domain, and the links to the page are relative, since the
 * build does not know which host will serve it. The entries' text is dedicated to the public domain under CC0 1.0; the
 * instruments it describes are their issuers'. It is a summary for reading, not legal advice.
 */
import { CLOCK, type ClockRow } from "./regulatoryClock";

export const FEED_FILES = { atom: "feeds/regulatory-clock.atom", json: "feeds/regulatory-clock.json" } as const;
export const FEED_TAG = "tag:quantum.daemons.jp,2026-12-03:qsh/regulatory-clock";
export const CC0_URL = "https://creativecommons.org/publicdomain/zero/1.0/";
export const FEED_TITLE = "QSH regulatory clock";
export const FEED_SUBTITLE =
  "Dated post-quantum and AI-transparency obligations, each with whom it binds and how firm it is, as the QSH Value page shows them. A summary for reading, not legal advice.";
export const FEED_RIGHTS =
  "CC0 1.0 Universal: the text of these entries is dedicated to the public domain. The instruments they describe are their issuers'.";
export const FEED_AUTHOR = "Quantum Daemons";
/** The page the rows are on, relative to the feed's host. */
export const FEED_PAGE = "/value#clock";

export interface Generator {
  name: string;
  version: string;
}

/** The day as a time, midnight in Japan, where the rows are kept. */
export const dayTime = (day: string) => `${day}T00:00:00+09:00`;

export const entryId = (r: ClockRow) => `${FEED_TAG}:${r.id}`;
export const entryTitle = (r: ClockRow) => `${r.when}, ${r.lane}: ${r.short}`;

/** The entry's text: every field the page's table shows, in words, with the sources' addresses. */
export function entryText(r: ClockRow): string {
  return [
    `${r.instrument}.`,
    `Binds: ${r.binds}.`,
    `What: ${r.what}.`,
    `Firmness: ${r.firmness}.`,
    ...r.sources.map((s) => `Source: ${s.label}, ${s.url}`),
  ].join("\n");
}

/** Newest change first; rows that changed on the same day in the clock's own order. */
export function feedOrder(rows: readonly ClockRow[]): ClockRow[] {
  return rows
    .map((r, i) => ({ r, i }))
    .sort((a, b) => b.r.changed.localeCompare(a.r.changed) || a.i - b.i)
    .map(({ r }) => r);
}

export function feedUpdated(rows: readonly ClockRow[]): string {
  return rows.reduce((m, r) => (r.changed > m ? r.changed : m), rows[0].changed);
}

const xml = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

export function atomFeed(generator: Generator, rows: readonly ClockRow[] = CLOCK): string {
  const out = [
    '<?xml version="1.0" encoding="utf-8"?>',
    '<feed xmlns="http://www.w3.org/2005/Atom" xml:lang="en">',
    `  <id>${FEED_TAG}</id>`,
    `  <title>${xml(FEED_TITLE)}</title>`,
    `  <subtitle>${xml(FEED_SUBTITLE)}</subtitle>`,
    `  <updated>${dayTime(feedUpdated(rows))}</updated>`,
    `  <author><name>${xml(FEED_AUTHOR)}</name></author>`,
    `  <rights>${xml(FEED_RIGHTS)}</rights>`,
    `  <link rel="self" type="application/atom+xml" href="/${FEED_FILES.atom}"/>`,
    `  <link rel="alternate" type="text/html" href="${FEED_PAGE}"/>`,
    `  <link rel="license" href="${CC0_URL}"/>`,
    `  <generator version="${xml(generator.version)}">${xml(generator.name)}</generator>`,
  ];
  for (const r of feedOrder(rows)) {
    out.push(
      "  <entry>",
      `    <id>${entryId(r)}</id>`,
      `    <title>${xml(entryTitle(r))}</title>`,
      `    <updated>${dayTime(r.changed)}</updated>`,
      `    <link rel="alternate" type="text/html" href="${FEED_PAGE}"/>`,
      ...r.sources.map((s) => `    <link rel="related" href="${xml(s.url)}" title="${xml(s.label)}"/>`),
      `    <category term="${xml(r.lane)}" scheme="${FEED_TAG}:lane"/>`,
      `    <category term="${xml(r.firmness)}" scheme="${FEED_TAG}:firmness"/>`,
      `    <content type="text">${xml(entryText(r))}</content>`,
      "  </entry>",
    );
  }
  out.push("</feed>", "");
  return out.join("\n");
}

export function jsonFeed(generator: Generator, rows: readonly ClockRow[] = CLOCK): string {
  const feed = {
    version: "https://jsonfeed.org/version/1.1",
    title: FEED_TITLE,
    description: FEED_SUBTITLE,
    authors: [{ name: FEED_AUTHOR }],
    language: "en",
    _qsh: { rights: FEED_RIGHTS, license_url: CC0_URL, page: FEED_PAGE, generator, updated: dayTime(feedUpdated(rows)) },
    items: feedOrder(rows).map((r) => ({
      id: entryId(r),
      title: entryTitle(r),
      content_text: entryText(r),
      date_modified: dayTime(r.changed),
      external_url: r.sources[0]?.url,
      tags: [r.lane, r.firmness],
      _qsh: { lane: r.lane, when: r.when, instrument: r.instrument, binds: r.binds, what: r.what, firmness: r.firmness, sources: r.sources },
    })),
  };
  return `${JSON.stringify(feed, null, 2)}\n`;
}
