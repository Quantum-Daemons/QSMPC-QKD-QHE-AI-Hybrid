/**
 * The debugging port of the headless Chrome that check_text_overlap.mjs, check_csp.mjs, live_walk.mjs and
 * check_links.mjs each start (Round 86, batch 46).
 *
 * Each of those scripts starts Chrome on a fixed port and then attaches to whatever answers on
 * 127.0.0.1 at that port. A browser that is already there answers too, and the script then drives it:
 * it opens its tabs in that browser, reports on what that browser shows, and at the end stops only the
 * Chrome it started itself, which, finding the port taken, had come up on [::1] or not at all. Nothing
 * fails. Two runs on 2026-12-18 did this:
 *   - a 320 x 800 layout scan's Chrome outlived its scan by ten hours on port 9355, the port the gate's
 *     first layout scan uses, and a later run had opened localhost:4199/validations in it;
 *   - a live walk on its default port, 9358, started while the gate's DejaVu layout scan held that port,
 *     attached to the scan's browser, and hung when the gate stopped and took that browser with it.
 * The first is how such a browser is left behind: `timeout`, which the gate wraps around every scan, ends
 * node with SIGTERM, and node's default for SIGTERM is to exit without running the script's `finally`, so
 * the Chrome it spawned keeps running. The gate's page port has had a check like this since Round 86
 * ("port 4182 already serves something"); the debugging ports had none.
 *
 * So a script asks two things of this module: refuse to start while its port answers, and take its browser
 * down with it when it is stopped by a signal. tests/test_r86_debugging_port_guard.py holds all four
 * scripts to both.
 */

/** Exit with status 2, saying why, if anything answers on 127.0.0.1:`port` — the address the scripts
 *  attach to. Any HTTP answer counts, not only a browser's: the script would try to drive it either way. */
export async function refuseABusyDebuggingPort(port, who) {
  let answered = false;
  try {
    await fetch(`http://127.0.0.1:${port}/json/version`, { signal: AbortSignal.timeout(2000) });
    answered = true;
  } catch {
    // refused, reset or timed out: nothing is listening there, which is what a fresh run needs
  }
  if (answered) {
    console.error(`${who}: something already answers on debugging port ${port}, probably a browser left by an interrupted `
      + `run or another check running at the same time. This script would drive it instead of its own. Stop it, or set `
      + `CDP_PORT to a free port, and run this again.`);
    process.exit(2);
  }
}

/** On SIGTERM, SIGINT or SIGHUP, stop `browser` (the spawned Chrome), run `cleanup` (its profile), and exit
 *  with 128 plus the signal's number, as a shell would report it. Without this the browser outlives the script. */
export function stopTheBrowserWithTheScript(browser, cleanup) {
  const numbers = { SIGHUP: 1, SIGINT: 2, SIGTERM: 15 };
  for (const [signal, number] of Object.entries(numbers)) {
    process.once(signal, () => {
      try { browser.kill("SIGKILL"); } catch { /* already gone */ }
      try { cleanup?.(); } catch { /* a throwaway profile */ }
      process.exit(128 + number);
    });
  }
}
