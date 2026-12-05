/**
 * A card's data credit: the citation, the licence linked, then what was changed.
 *
 * Where the citation already names the licence, the link goes on that name rather than printing the licence a second
 * time (Round 86, batch 29). The content review of 2026-12-04 read the finance QCNN card as "..., CDLA-Sharing-1.0;
 * synthetic transactions. Licence CDLA-Sharing-1.0; Figures on the test window ...", and the DeFi card the same with
 * "CC BY 4.0" in the citation and "CC-BY-4.0" after it: the licence twice, and a sentence begun after a semicolon.
 * The name is matched with a hyphen and a space taken as the same separator, since the two spellings both occur.
 */
const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const sentence = (t: string) => (/[.!?]$/.test(t.trim()) ? t.trim() : `${t.trim()}.`);

/** Where `citation` names `licence`, with "-" and " " as the same separator; null when it does not. */
export function licenceNamedIn(citation: string, licence: string): { at: number; text: string } | null {
  const parts = licence.trim().split(/[-\s]+/).filter(Boolean);
  if (!parts.length) return null;
  const m = new RegExp(parts.map(escape).join("[-\\s]+")).exec(citation);
  return m ? { at: m.index, text: m[0] } : null;
}

/** The citation with the licence linked where it names it, or the licence after it: for a credit with no changes line
 *  (the telecom content review of 2026-12-05 read "5G-NIDD, CC-BY-4.0; ..., CC BY 4.0." on two cards). */
export function CitedLicence({ citation, licence, url }: { citation: string; licence: string; url: string }) {
  const cited = sentence(citation);
  const named = licenceNamedIn(cited, licence);
  const link = (text: string) => <a href={url} target="_blank" rel="noreferrer">{text}</a>;
  return named
    ? <>{cited.slice(0, named.at)}{link(named.text)}{cited.slice(named.at + named.text.length)}</>
    : <>{cited} Licence {link(licence)}.</>;
}

export default function DataCredit({ citation, licence, url, changes }: {
  citation: string; licence: string; url: string; changes: string;
}) {
  return <><CitedLicence citation={citation} licence={licence} url={url} />{" "}{sentence(changes)}</>;
}
