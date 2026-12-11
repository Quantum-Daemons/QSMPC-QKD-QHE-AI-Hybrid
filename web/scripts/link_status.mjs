// How the post-deploy link check (scripts/check_links.mjs) asks one link, in a module of its own so a test can ask a
// local server (Round 86).
//
// HEAD first; GET when HEAD is refused, or answered with a code a GET need not share. 2026-12-11: the NIST server that
// a DOI for NIST IR 8547 redirects to answered HEAD for the report's PDF with 404 and GET with 200, so the check listed
// a live primary source as dead (the same user agent gets both answers: it is the method, not the agent). A 404 or 410
// to HEAD is now asked again with GET, and only a GET's 404 or 410 counts as dead. Once a GET's status is read its body
// is cancelled: the check wants the status, not the file.
export const RETRY_WITH_GET = [400, 403, 404, 405, 406, 410, 429, 501];

export async function linkStatus(url, { timeoutMs = 25000 } = {}) {
  for (const method of ["HEAD", "GET"]) {
    try {
      const r = await fetch(url, { method, redirect: "follow", signal: AbortSignal.timeout(timeoutMs),
        headers: { "user-agent": "Mozilla/5.0 (X11; Linux x86_64) link-check", accept: "*/*" } });
      if (r.body) await r.body.cancel().catch(() => {});
      if (method === "HEAD" && RETRY_WITH_GET.includes(r.status)) continue;
      return r.status;
    } catch (e) {
      if (method === "HEAD") continue;
      return `no answer (${e.name})`;
    }
  }
  return "no answer";
}
