#!/usr/bin/env bash
# Run every BLOCKING gate .github/workflows/ci.yml runs, locally, in CI's own order (with QSH_GATE_PARALLEL=1 the test
# suite runs beside steps 8 and 8b instead: see step 1).
#
# Why this exists: for a whole round the local gate was `pytest -m "not slow"` + `tsc --noEmit` +
# `npm run build`, all three green, while CI was RED on every push. The failure was a single ruff
# E702 in a file the blocking lint covers. Local-green and CI-green are different claims, and the
# difference is silent - `git push` succeeds either way, and the demo deploys fine from a red commit
# because the VPS pulls the branch rather than a CI artifact.
#
# Usage:  bash scripts/ci_local.sh
# Exit 0 means every blocking CI gate would pass on this tree.

set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
fail=0
step() { printf '\n=== %s ===\n' "$1"; }
ok()   { printf '  PASS  %s\n' "$1"; }
bad()  { printf '  FAIL  %s\n' "$1"; fail=1; }

step "1/18 test suite (pytest -m 'not slow')"
# QSH_REQUIRE_BROWSER_GATES=1 matches what ci.yml sets, and it is the whole point of running here:
# the three cross-language gates are the only checks that can see a change reaching one language and
# not the other, and their skip-when-esbuild-is-absent is exactly the hole a one-language fix ships
# through. This machine HAS esbuild, so the variable costs nothing and turns a silent skip - from a
# stray `npm ci` failure, a pruned node_modules, a renamed binary - into a failure.
# QSH_REQUIRE_LIBSODIUM=1, also as ci.yml sets it, does the same for the OPRF's libsodium (Round 85).
# QSH_GATE_PARALLEL=1 (the owner's choice of 2026-11-26): the suite starts in step 8 instead, in the background, after
# every step that writes a file it reads (the generated config and prose, the wasm, the web build and its notices, the
# scan's own build) and beside the two text-layout scans, which then run at once, the README diagrams and the CSP check.
# Its verdict prints after step 8b, before step 9. The checks are the same; unset, the order is CI's, as above.
# QSH_PUBLISHED_GRAPHS names a checkout that holds the published ONNX graphs, which are gitignored and so absent from
# every worktree; tests/test_r86_published_rescore.py serves a graph absent here from there, under the page's digest
# check, and QSH_REQUIRE_PUBLISHED_GRAPHS=1 makes a graph found in neither a failure rather than a skip (2026-11-28:
# until then the only test that runs the real runtime on every published graph skipped in every worktree gate).
# QSH_C2PATOOL names c2patool 0.29.1, or a wrapper that runs it in a container (it needs glibc 2.38);
# tests/test_r86_c2pa_c2patool.py reads the C2PA twins with it, and QSH_REQUIRE_C2PATOOL=1 fails its absence, as ci.yml does.
run_pytest() {
  HF_HUB_OFFLINE=1 QSH_REQUIRE_BROWSER_GATES=1 QSH_REQUIRE_LIBSODIUM=1 "$PY" -m pytest -m "not slow" -q -p no:warnings \
    >/tmp/ci_pytest.log 2>&1
}
PYTEST_PID=""
start_suite() { if [ "${QSH_GATE_PARALLEL:-0}" = 1 ] && [ -z "$PYTEST_PID" ]; then run_pytest & PYTEST_PID=$!; fi; }
if [ "${QSH_GATE_PARALLEL:-0}" = 1 ]; then
  printf '  ....  deferred to step 8 (QSH_GATE_PARALLEL=1); its verdict prints after step 8b\n'
else
  run_pytest && ok "tests" || { bad "tests"; tail -20 /tmp/ci_pytest.log; }
fi

step "2/18 config parity (defaults.py -> config.defaults.json)"
# THE GENERATOR'S EXIT STATUS IS TESTED, because it decides what the diff below means.
# This read `>/dev/null 2>&1` with the status discarded. Both generators write their artifact LAST,
# so any exception before that leaves the committed file byte-identical and `git diff --quiet`
# returns 0 - the gate then prints "in sync" for a generator that crashed. Seeded by raising at the
# top of `export_config.py`: exit 1, verdict PASS. These two were the only commands in this script
# whose status was neither tested nor logged, which makes this DP2 ("the build's exit status is
# captured and printed, never redirected to /dev/null") broken inside the script that enforces it.
if ! "$PY" scripts/export_config.py >/tmp/ci_export_config.log 2>&1; then
  bad "scripts/export_config.py FAILED - the diff below would say 'in sync' for a file it never wrote"
  tail -15 /tmp/ci_export_config.log
elif git diff --quiet -- web/src/lib/config.defaults.json; then
  ok "config.defaults.json in sync"
else
  bad "config.defaults.json is stale - commit the regenerated file"
fi

step "3/18 generated artifacts match their generator and their history"
"$PY" scripts/check_generated_prose.py \
  && ok "prose matches generators; no recorded field vanished" \
  || bad "a prose field was hand-edited, or a measurement disappeared"

step "4/18 lint, BLOCKING scope (this is the one that was red)"
"$PY" -m ruff check src/qsh/models scripts/train scripts/publish_hf.py scripts/data \
  && ok "ruff blocking scope" || bad "ruff blocking scope"
# Over every Python file, because an undefined name is a NameError waiting on a path no test runs. A refactor of the finance
# sample builder left six in scripts/prep_model_inputs.py, outside the scope above, and only a rebuild would have shown them.
"$PY" -m ruff check --select F821 src tests api scripts \
  && ok "no undefined name anywhere" || bad "an undefined name"

step "5/18 no confidential files tracked"
make check-secrets >/dev/null 2>&1 && ok "no confidential files" || bad "confidential files tracked"

step "6/18 no Japanese in public files"
# Scope is EVERY TRACKED FILE, with `grep -I` skipping binaries. It was a six-extension list
# (*.py *.ts *.tsx *.md *.yml *.sh) until Round 34, and the comment above it claimed the Round 33 fix
# had made "public mean exactly tracked". It had not: public meant tracked AND one of six extensions,
# leaving 122 of 356 tracked files unscanned - 59 .json, 7 .txt, 7 .tsv, 5 .tex, 3 .yaml. A
# Japanese-language note saved as notes.txt or strategy.json passed both this gate and
# check-secrets. Claiming a scope the code does not have is the "gate blind to its own scope" defect
# this project keeps finding, and it was in the comment I wrote when fixing the previous instance.
#
# LATENT HAZARD, recorded rather than fixed blind: `xargs` exits 123 if ANY batch exits non-zero, so a
# match in batch 1 with no match in batch 2 still yields 123 and the `if` takes the ok branch - a false
# pass. Harmless today because the file list is one batch (about 9 KB against a 128 KB command buffer),
# and it would take roughly a 14x growth in tracked files to split. Re-check if that changes.
if git ls-files -sz | awk -v RS='\0' -v ORS='\0' '$1 != "160000" { sub(/^[^\t]*\t/, ""); print }' \
     | xargs -0 -r grep -IlP '[\x{3040}-\x{309F}\x{30A0}-\x{30FF}\x{4E00}-\x{9FFF}]'; then
  bad "Japanese characters in public files (listed above)"
else
  ok "no Japanese in public files"
fi

step "7/18 no model artifacts committed"
if git ls-files | grep -E '\.(onnx|safetensors|pt|pth|h5|npy)$'; then
  bad "model artifacts committed - publish to the Hub instead"
else
  ok "no model artifacts committed"
fi

step "8/18 web typecheck, build and text layout"
# Round 65: the MPC tier's wasm is built first, by the web image's own Rust stage (scripts/build_wasm.sh),
# which also runs the crate's `cargo test` and writes the third-party notices. Docker layer caching makes
# this seconds when wasm/qsh-mpc has not changed. Without it tsc cannot resolve clientMPC.ts's import.
bash scripts/build_wasm.sh >/tmp/ci_wasm.log 2>&1 \
  && ok "MPC and threshold-aggregation wasm built; cargo and go tests passed; notices written" || { bad "wasm build (scripts/build_wasm.sh)"; tail -15 /tmp/ci_wasm.log; }
# Without node_modules/.tmp, as on CI's clean checkout: a build's `tsc -b` leaves the config project's outputs there,
# and with them a file in both TypeScript projects passed here and failed CI with TS6305 (2026-12-03).
rm -rf web/node_modules/.tmp
( cd web && npx tsc --noEmit >/tmp/ci_tsc.log 2>&1 ) \
  && ok "tsc --noEmit" || { bad "tsc --noEmit"; tail -15 /tmp/ci_tsc.log; }
# Round 74: JSX drops a line break where it meets a value, and a caption read "0.644against".
( cd web && npm run --silent check:jsx-spaces >/tmp/ci_jsxsp.log 2>&1 ) \
  && ok "JSX text keeps its spaces" || { bad "JSX text loses a space at a line break"; tail -8 /tmp/ci_jsxsp.log; }
( cd web && npm run build >/tmp/ci_build.log 2>&1 ) \
  && ok "npm run build" || { bad "npm run build"; tail -15 /tmp/ci_build.log; }
# Round 74: a copied worker named a source map the build did not ship.
( cd web && npm run --silent check:source-maps >/tmp/ci_srcmap.log 2>&1 ) \
  && ok "no dangling source-map references in the build" || { bad "a built file names a source map that is not shipped"; tail -6 /tmp/ci_srcmap.log; }
# Round 86: the npm packages' notices travel with the bundle (licenses/js-bundle.txt, written by vite.config.ts).
( cd web && npm run --silent check:js-notices >/tmp/ci_jsnotices.log 2>&1 ) \
  && ok "the bundle's npm packages each carry their notice" || { bad "a bundled npm package has no notice"; tail -8 /tmp/ci_jsnotices.log; }
# Round 80: text drawn over text, out of the box it labels, or clipped by its chart, and HTML tables
# wider than their box, on every page after a run. The user found labels overflowing and overlapping
# in the run diagrams, and looking further found an axis title over its ticks, a class name cut off
# below its chart and titles cut off above theirs; no gate measured any of it. Since Round 86 it also
# measures text contrast (SC 1.4.3), header cells (SC 1.3.1) and the load's layout shift, all three of
# which the audit of the deployed pages found failing (281 findings there, none on the fix). A client-only build,
# served on its own port, scanned in a headless Chrome in this machine's font and again in DejaVu Sans,
# the CI runner's font, which is wider (Round 84), then torn down.
SCAN_OUT=$(mktemp -d)
# Round 86: a run interrupted here left its `vite preview` listening. The next run's --strictPort server then exited, curl answered from the old one, and the scan reported on a build from
# before the fix. So the port must be free before the server starts, the page it serves must be the build just made, the server goes away on any exit, and a scan that hangs fails.
# shellcheck disable=SC2064
trap "pkill -f 'vite preview --outDir $SCAN_OUT' 2>/dev/null; rm -rf '$SCAN_OUT'" EXIT
if curl -sf -o /dev/null http://localhost:4182/; then
  bad "text layout: port 4182 already serves something, probably a preview left by an interrupted run: stop it and run this again"
elif ( cd web && VITE_CLIENT_ONLY=1 npx vite build --outDir "$SCAN_OUT" >/tmp/ci_scanbuild.log 2>&1 ); then
  ( cd web && exec npx vite preview --outDir "$SCAN_OUT" --port 4182 --strictPort >/tmp/ci_preview.log 2>&1 ) &
  for _ in $(seq 1 30); do curl -sf -o /dev/null http://localhost:4182/ && break; sleep 1; done
  BUILT=$(grep -o 'assets/index-[A-Za-z0-9_-]*\.js' "$SCAN_OUT/index.html" | head -1)
  curl -sf http://localhost:4182/ | grep -q "$BUILT" \
    || bad "text layout: the page on port 4182 is not the build just made"
  # Each scan runs its own headless Chrome on its own debugging port (CDP_PORT, check_text_overlap.mjs), so with
  # QSH_GATE_PARALLEL=1 the two run at once against the one preview server, beside the suite; unset, one after the other.
  scan_system() { ( cd web && CDP_PORT=9355 timeout 1500 node scripts/check_text_overlap.mjs http://localhost:4182 1280 720 >/tmp/ci_textlayout.log 2>&1 ); }
  # Round 84: and again in DejaVu Sans, the CI runners' system-ui. The telecom plane charts' ticks met
  # their rotated title there while this machine's Noto passed, so the push was the first run that
  # saw it. `web/scripts/fonts-dejavu.conf` prepends DejaVu Sans to system-ui and the sans families.
  scan_dejavu() { ( cd web && CDP_PORT=9358 FONTCONFIG_FILE="$PWD/scripts/fonts-dejavu.conf" timeout 1500 node scripts/check_text_overlap.mjs http://localhost:4182 1280 720 >/tmp/ci_textlayout_dejavu.log 2>&1 ); }
  start_suite
  if [ "${QSH_GATE_PARALLEL:-0}" = 1 ]; then
    scan_system & scan_system_pid=$!
    scan_dejavu & scan_dejavu_pid=$!
    wait "$scan_system_pid"; scan_system_rc=$?
    wait "$scan_dejavu_pid"; scan_dejavu_rc=$?
  else
    scan_system; scan_system_rc=$?
    scan_dejavu; scan_dejavu_rc=$?
  fi
  [ "$scan_system_rc" = 0 ] \
    && ok "no text over text, out of its box or clipped, no table wider than its box, no text under WCAG contrast, no table without a header cell, no layout shift of 0.1 while loading, on any page" \
    || { bad "text layout (web/scripts/check_text_overlap.mjs)"; grep -E "FAIL|^ +\[" /tmp/ci_textlayout.log | head -20; }
  [ "$scan_dejavu_rc" = 0 ] \
    && ok "the same layout scan in DejaVu Sans, the CI runners' font" \
    || { bad "text layout in DejaVu Sans (web/scripts/check_text_overlap.mjs, FONTCONFIG_FILE=web/scripts/fonts-dejavu.conf)"; grep -E "FAIL|^ +\[|page font" /tmp/ci_textlayout_dejavu.log | head -20; }
  pkill -f "vite preview --outDir $SCAN_OUT" 2>/dev/null
else
  bad "client-only build for the text-layout scan"; tail -8 /tmp/ci_scanbuild.log
fi
start_suite                                         # the branches above that did not reach the scans: the suite still runs
# Round 80, by the owner's choice: the README's Mermaid diagrams, laid out and fitting GitHub's column.
( cd web && npm run --silent check:readme-mermaid >/tmp/ci_mermaid.log 2>&1 ) \
  && ok "README diagrams: no label out of its node, over another or crossed; each fits 830 px" \
  || { bad "README diagram layout (web/scripts/check_readme_mermaid.mjs)"; grep -E "FAIL" /tmp/ci_mermaid.log | head -12; }

step "8b/18 the site under its Content-Security-Policy, through the image's own Caddy"
# Round 86 (2026-11-20, the owner's choice of an enforced policy): `vite preview` sends none of Caddy's headers, so the
# layout scan above cannot see a violation. The client-only build above, with the walkthrough the image builds, is
# served by the Caddy image the web image uses and by docker/env/Caddyfile.client-only, and web/scripts/check_csp.mjs
# walks every page, tab, run and action with each worker attached. A violation anywhere fails; so does being unable to
# serve it (no docker here is unchecked, not a pass). The walkthrough is on an origin of its own, as on the demo
# (QSH_WALKTHROUGH_ORIGIN, 2026-11-20): http://127.0.0.1:4183, which the walk reaches through the app's 301.
CSP_DIR=$(mktemp -d)
WALK_ORIGIN_CI=http://127.0.0.1:4183
CADDY_IMAGE=$(grep -oE '^FROM caddy:[^ ]+' docker/Dockerfile.web | head -1 | cut -d' ' -f2)
if [ ! -f "$SCAN_OUT/index.html" ]; then
  bad "CSP: no client-only build to serve (the layout step's build failed)"
elif ! docker info >/dev/null 2>&1; then
  bad "CSP: docker is not available here, so the policy is unchecked"
elif curl -sf -o /dev/null http://localhost:4183/; then
  bad "CSP: port 4183 already serves something, probably a container left by an interrupted run: stop it and run this again"
elif cp -r "$SCAN_OUT" "$CSP_DIR/srv" && cp docker/env/Caddyfile.client-only "$CSP_DIR/Caddyfile" \
     && docker build -q --target walkthrough -t qsh-ci-walkthrough -f docker/Dockerfile.web . >/tmp/ci_csp_walkthrough.log 2>&1 \
     && cid=$(docker create qsh-ci-walkthrough) && docker cp "$cid:/out" "$CSP_DIR/srv/walkthrough" >>/tmp/ci_csp_walkthrough.log 2>&1 \
     && docker rm "$cid" >/dev/null; then
  docker run -d --rm --name qsh-ci-csp -p 127.0.0.1:4183:80 -e SITE_ADDRESS=:80 -e QSH_WALKTHROUGH_ORIGIN=$WALK_ORIGIN_CI \
    -v "$CSP_DIR/srv:/srv:ro,z" -v "$CSP_DIR/Caddyfile:/etc/caddy/Caddyfile:ro,z" "$CADDY_IMAGE" >/tmp/ci_csp_caddy.log 2>&1
  for _ in $(seq 1 30); do curl -sf -o /dev/null http://localhost:4183/ && break; sleep 1; done
  ( cd web && timeout 1800 node scripts/check_csp.mjs http://localhost:4183 >/tmp/ci_csp.log 2>&1 ) \
    && { ok "no CSP violation on any page, worker, run or action, under the image's Caddy and its Caddyfile"
         grep -E '^the Report-Only candidate' /tmp/ci_csp.log | sed 's/^/        note: /'; true; } \
    || { bad "CSP (web/scripts/check_csp.mjs)"; grep -E "FAIL|^ {7}|problem" /tmp/ci_csp.log | head -20; }
  # Round 86 (2026-12-02, the owner's choice): the live walk on the same site, the one run on the deployed site after a
  # deploy (web/scripts/live_walk.mjs; its pages and buttons in web/scripts/walk_targets.mjs): every run to its last
  # stage, the event log and metrics, every re-score, each card that appears after a run pressed and its result read,
  # the QCNN under CKKS and the encoder card against the clear, then each tab, collapsible section, scroll step, chart
  # readout and table read for a value gone wrong, and every request held to GET and to the site and the Hub. The
  # published models come from the Hub, so it needs the network, as the runs above do. About twenty minutes.
  ( cd web && CDP_PORT=9358 timeout 2700 node scripts/live_walk.mjs http://localhost:4183 >/tmp/ci_walk.log 2>&1 ) \
    && ok "the live walk: every run, re-score, encrypted path, after-run card, tab, section, chart readout and request read clean" \
    || { bad "the live walk (web/scripts/live_walk.mjs)"; grep -E "FAIL|^ {7}|problem" /tmp/ci_walk.log | head -24; }
  # Where the walkthrough is: on its own origin the app's /walkthrough/ moves there, that origin answers no app page,
  # and it sends the walkthrough's policy and not the app's Report-Only candidate.
  moved=$(curl -s -o /dev/null -w '%{http_code} %{redirect_url}' http://localhost:4183/walkthrough/)
  apppage=$(curl -s -o /dev/null -w '%{http_code}' "$WALK_ORIGIN_CI/usecase/medical_fl")
  walkh=$(curl -s -D - -o /dev/null "$WALK_ORIGIN_CI/" | tr -d '\r')
  if [ "$moved" = "301 $WALK_ORIGIN_CI/" ] && [ "$apppage" = 404 ] && printf '%s' "$walkh" | grep -qi "^content-security-policy: .*'unsafe-eval'" \
     && ! printf '%s' "$walkh" | grep -qi '^content-security-policy-report-only'; then
    ok "the walkthrough on its own origin: the app's /walkthrough/ answers 301 there, and that origin serves only the walkthrough, under its policy"
  else
    bad "CSP: the walkthrough's own origin (moved: $moved; an app page there: $apppage)"
  fi
  docker stop qsh-ci-csp >/dev/null 2>&1
  # The check must see a broken policy, as CI requires too: the same site under a policy without 'wasm-unsafe-eval' must
  # fail on a page that compiles WebAssembly, and fail for that reason (a Chrome that never started also exits 1).
  sed "s/script-src 'self' 'wasm-unsafe-eval';/script-src 'self';/" "$CSP_DIR/Caddyfile" > "$CSP_DIR/Caddyfile.broken"
  if cmp -s "$CSP_DIR/Caddyfile" "$CSP_DIR/Caddyfile.broken"; then
    bad "CSP: the broken-policy seed changed nothing in the Caddyfile"
  elif curl -sf -o /dev/null http://localhost:4184/; then
    bad "CSP: port 4184 already serves something, probably a container left by an interrupted run: stop it and run this again"
  else
    docker run -d --rm --name qsh-ci-csp-broken -p 127.0.0.1:4184:80 -e SITE_ADDRESS=:80 \
      -v "$CSP_DIR/srv:/srv:ro,z" -v "$CSP_DIR/Caddyfile.broken:/etc/caddy/Caddyfile:ro,z" "$CADDY_IMAGE" >>/tmp/ci_csp_caddy.log 2>&1
    for _ in $(seq 1 30); do curl -sf -o /dev/null http://localhost:4184/ && break; sleep 1; done
    if ( cd web && CDP_PORT=9357 CSP_PAGES=/usecase/medical_fl timeout 600 node scripts/check_csp.mjs http://localhost:4184 \
         >/tmp/ci_csp_broken.log 2>&1 ); then
      bad "CSP: the check passed a policy without 'wasm-unsafe-eval', so it would not see a broken one"
    elif grep -A40 '^  FAIL /usecase/medical_fl' /tmp/ci_csp_broken.log | grep -qi 'wasm'; then
      ok "the check fails the same site under a policy without 'wasm-unsafe-eval', naming WebAssembly, as it must"
    else
      bad "CSP: the broken-policy run failed, but not on WebAssembly"; tail -8 /tmp/ci_csp_broken.log
    fi
    # This one runs without QSH_WALKTHROUGH_ORIGIN, the default: the walkthrough at /walkthrough/, under its policy.
    if curl -s -D - -o /dev/null http://localhost:4184/walkthrough/ | tr -d '\r' | grep -qi "^content-security-policy: .*'unsafe-eval'"; then
      ok "without the setting, the walkthrough stays at /walkthrough/ under its own policy"
    else
      bad "CSP: without QSH_WALKTHROUGH_ORIGIN, /walkthrough/ did not serve the walkthrough under its policy"
    fi
    docker stop qsh-ci-csp-broken >/dev/null 2>&1
  fi
else
  bad "CSP: could not assemble the site with its walkthrough"; tail -8 /tmp/ci_csp_walkthrough.log
fi
rm -rf "$CSP_DIR"

if [ -n "$PYTEST_PID" ]; then
  printf '\n=== 1/18 test suite (pytest -m %s): its verdict, run beside steps 8 and 8b ===\n' "'not slow'"
  if wait "$PYTEST_PID"; then ok "tests"; else bad "tests"; tail -20 /tmp/ci_pytest.log; fi
fi

step "9/18 PQC conformance (FIPS 203 s7.2 negatives + FIPS 204 sizes)"
# Offline by design: reads the vendored CC0 snapshot in web/scripts/vectors. It was ungated for
# several rounds because it used to fetch its vectors, and the only way to gate a network check is a
# skip-on-failure fallback -- which for THIS check would be worse than not running it, since it
# exists to catch a library that silently accepts malformed keys.
( cd web && npm run --silent check:pqc >/tmp/ci_pqc.log 2>&1 ) \
  && ok "PQC conformance" || { bad "PQC conformance"; tail -12 /tmp/ci_pqc.log; }

# PQ24: the same seeds through @noble/post-quantum and the browser's own ML-DSA and ML-KEM. The ACVP
# vectors above check one library against the standard; a bug it shares with nothing would still pass
# them. This checks it against another implementation, in another language, written by other people.
# Required here, where Chrome is known to have the algorithms; CI allows an older runner Chrome to
# skip the algorithms but never a disagreement.
( cd web && npm run --silent check:webcrypto >/tmp/ci_webcrypto.log 2>&1 ) \
  && ok "A second implementation agrees (browser WebCrypto)" \
  || { bad "A second implementation agrees (browser WebCrypto)"; tail -14 /tmp/ci_webcrypto.log; }

step "10/18 QKD model plumbing and identities"
# Separate from the build for the same reason the gate above is: a green typecheck says nothing about
# whether config reaches the model. It did not - `error_correction_eff` had no reader in web/src and
# the browser ran on a literal that happened to match. This mutates the live config and requires the
# output to follow BY THE PREDICTED RATIO; a before/after diff is passed by a reader that reads
# nothing. Also asserts the CHSH/Werner identity at full precision, after the published relation
# turned out not to be the implemented one and to have passed only because both printed as "2.7".
( cd web && npm run --silent check:qkd >/tmp/ci_qkd.log 2>&1 ) \
  && ok "QKD plumbing" || { bad "QKD plumbing"; tail -12 /tmp/ci_qkd.log; }

step "11/18 Federated secure aggregation"
# The sharpest case of the same class. The diagram said "pairwise masking (demo keys)" and the DAG
# said "(secure aggregation)" while clientQFL summed plaintext updates, with `secureAgg: true` a
# literal on the return line. Every gate above stayed green throughout, because none of them can see
# a figure asserting a property of code in another file. This asserts it on the function: masks
# applied, keyed by each pair's X25519 secret through HKDF and untouched by the session key (Round 84),
# fresh per round, cancelling to a bit-identical weighted mean, and no plaintext path to fall back into.
( cd web && npm run --silent check:qfl >/tmp/ci_qfl.log 2>&1 ) \
  && ok "federated secure aggregation" || { bad "federated secure aggregation"; tail -12 /tmp/ci_qfl.log; }
# Round 86: the four hospitals' aggregation, five ways and a DP row, on the Lattigo wasm built in step 3 and the real
# node-seal; and the genomics page's threshold sum.
( cd web && npm run --silent check:fed-agg >/tmp/ci_fed_agg.log 2>&1 ) \
  && ok "the four hospitals' aggregation, five ways and a DP row: BGV equals the masks to the bit, CKKS within its bounds" || { bad "the encrypted aggregation"; tail -12 /tmp/ci_fed_agg.log; }

step "11b/18 The CNN student under MPC"
( cd web && npm run --silent check:hybrid-cnn >/tmp/ci_hybrid_cnn.log 2>&1 ) \
  && ok "the CNN student under MPC matches the clear network" || { bad "the CNN student under MPC"; tail -12 /tmp/ci_hybrid_cnn.log; }

step "11g/18 The finance MLPs under MPC"
( cd web && npm run --silent check:hybrid-mlp >/tmp/ci_hybrid_mlp.log 2>&1 ) \
  && ok "the finance MLPs under MPC match the logits their trainer recorded" || { bad "the finance MLPs under MPC"; tail -12 /tmp/ci_hybrid_mlp.log; }

step "11i/18 The compact GNN under MPC"
( cd web && npm run --silent check:hybrid-gnn >/tmp/ci_hybrid_gnn.log 2>&1 ) \
  && ok "the compact GNN under MPC matches the logits its trainer recorded" || { bad "the compact GNN under MPC"; tail -12 /tmp/ci_hybrid_gnn.log; }

step "11k/18 What IBM's Multi-GNN read for each scored transfer"
( cd web && npm run --silent check:graph-neighbourhood >/tmp/ci_graph_nb.log 2>&1 ) \
  && ok "the IBM tab's neighbourhood counts match the hand-counted graph" || { bad "the IBM tab's neighbourhood counts"; tail -12 /tmp/ci_graph_nb.log; }

step "11l/18 IBM's Multi-PNA+EU against the two models distilled from it"
( cd web && npm run --silent check:teacher-student >/tmp/ci_teacher_student.log 2>&1 ) \
  && ok "the teacher-student view pairs the recorded rows and refuses the seeded faults" || { bad "the teacher-student view"; tail -12 /tmp/ci_teacher_student.log; }

step "11h/18 The trained QCNN under CKKS"
( cd web && npm run --silent check:qcnn-ckks >/tmp/ci_qcnn_ckks.log 2>&1 ) \
  && ok "the trained QCNN under CKKS matches the circuit in the clear" || { bad "the trained QCNN under CKKS"; tail -12 /tmp/ci_qcnn_ckks.log; }

step "11j/18 The trained QCNN re-scored on its held-out rows"
( cd web && npm run --silent check:qcnn-rescore >/tmp/ci_qcnn_rescore.log 2>&1 ) \
  && ok "the circuit this page runs reproduces every recorded QCNN figure on its test split" || { bad "the QCNN re-score"; tail -12 /tmp/ci_qcnn_rescore.log; }

step "11c/18 The PSI among banks under MPC"
( cd web && npm run --silent check:multi-psi >/tmp/ci_multi_psi.log 2>&1 ) \
  && ok "the PSI among banks matches the intersection in the clear" || { bad "the PSI among banks under MPC"; tail -12 /tmp/ci_multi_psi.log; }

step "11d/18 The lending model and its private check"
( cd web && npm run --silent check:lending >/tmp/ci_lending.log 2>&1 && npm run --silent check:lending-private >>/tmp/ci_lending.log 2>&1 ) \
  && ok "the lending model and its private check" || { bad "the lending model and its private check"; tail -12 /tmp/ci_lending.log; }

step "11e/18 The CBOM against the vendored CycloneDX 1.7 schema"
$PY scripts/validate_cyclonedx.py web/public/cbom/qsh.cdx.json >/tmp/ci_cbom.log 2>&1 \
  && ok "the CBOM validates" || { bad "the CBOM"; tail -8 /tmp/ci_cbom.log; }

step "11m/18 Known vulnerabilities in the lockfiles (OSV-Scanner, offline databases)"
# CI's job `osv` downloads the databases each run. Here the scanner and a local copy of the databases come from
# QSH_OSV_SCANNER and QSH_OSV_DB; without them this prints a SKIP, which is not a pass, and QSH_REQUIRE_OSV=1 fails.
if [ -n "${QSH_OSV_SCANNER:-}" ] && [ -x "${QSH_OSV_SCANNER:-}" ] && [ -d "${QSH_OSV_DB:-}" ]; then
  OSV_SCANNER_LOCAL_DB_CACHE_DIRECTORY="$QSH_OSV_DB" bash scripts/scan_lockfiles.sh "$QSH_OSV_SCANNER" >/tmp/ci_osv.log 2>&1 \
    && ok "no advisory outside osv-scanner.toml's exceptions" || { bad "OSV-Scanner"; tail -20 /tmp/ci_osv.log; }
elif [ "${QSH_REQUIRE_OSV:-}" = "1" ]; then
  bad "OSV-Scanner: QSH_REQUIRE_OSV=1, and QSH_OSV_SCANNER or QSH_OSV_DB is not set"
else
  echo "  SKIP  OSV-Scanner: set QSH_OSV_SCANNER and QSH_OSV_DB to run it here (a skip, not a pass; CI runs it)"
fi

step "11n/18 The CBOM against this repository's rules (sbom-utility) and beside sbom-tools' reading"
# CI's job `sbom` downloads sbom-utility v1.0.1 and sbom-tools 0.4.0 each run. Here they come from QSH_SBOM_UTILITY and
# QSH_SBOM_TOOLS (a command: sbom-tools 0.4.0 needs glibc 2.38, so on an older machine it can be a wrapper that runs it in
# a container); without them this prints a SKIP, which is not a pass, and QSH_REQUIRE_SBOM_TOOLS=1 fails.
if [ -n "${QSH_SBOM_UTILITY:-}" ] && [ -x "${QSH_SBOM_UTILITY:-}" ] && [ -n "${QSH_SBOM_TOOLS:-}" ]; then
  SBT_OUT=$(mktemp -d /tmp/ci_sbomtools.XXXXXX)
  { "$QSH_SBOM_UTILITY" validate -i web/public/cbom/qsh.cdx.json --custom schemas/sbom-utility/qsh-cbom-rules.json --quiet \
      && { $QSH_SBOM_TOOLS validate "$PWD/web/public/cbom/qsh.cdx.json" --standard pqc --pqc-mode deadline --as-of "$(date -u +%Y-%m-%d)" \
             --offline -o json -O "$SBT_OUT/pqc.json"; [ $? -le 1 ]; } \
      && $PY scripts/compare_sbom_tools.py "$SBT_OUT/pqc.json"; } >/tmp/ci_sbomtools.log 2>&1 \
    && ok "the CBOM keeps this repository's rules, and every difference from sbom-tools is reviewed" \
    || { bad "sbom-utility or sbom-tools"; tail -12 /tmp/ci_sbomtools.log; }
elif [ "${QSH_REQUIRE_SBOM_TOOLS:-}" = "1" ]; then
  bad "sbom-utility and sbom-tools: QSH_REQUIRE_SBOM_TOOLS=1, and QSH_SBOM_UTILITY or QSH_SBOM_TOOLS is not set"
else
  echo "  SKIP  sbom-utility and sbom-tools: set QSH_SBOM_UTILITY and QSH_SBOM_TOOLS to run them here (a skip, not a pass; CI runs them)"
fi

step "11o/18 The CBOM against CISA's 2026 minimum elements (cdx-validate), control by control"
# CI's job `sbom` downloads cdx-validate each run. Here it comes from QSH_CDX_VALIDATE and must be the binary that
# schemas/cdx-validate/cisa-2026-expected.json names, by SHA-256; every control's status must be that file's. Without it
# this prints a SKIP, which is not a pass, and QSH_REQUIRE_CDX_VALIDATE=1 fails.
if [ -n "${QSH_CDX_VALIDATE:-}" ] && [ -x "${QSH_CDX_VALIDATE:-}" ]; then
  cdxv_want=$("$PY" -c "import json; print(json.load(open('schemas/cdx-validate/cisa-2026-expected.json'))['tool']['sha256'])")
  if [ "$(sha256sum "$QSH_CDX_VALIDATE" | cut -d' ' -f1)" != "$cdxv_want" ]; then
    bad "cdx-validate: QSH_CDX_VALIDATE is not the binary schemas/cdx-validate/cisa-2026-expected.json names"
  else
    CDXV_OUT=$(mktemp /tmp/ci_cdxv.XXXXXX)
    { "$QSH_CDX_VALIDATE" -i web/public/cbom/qsh.cdx.json --benchmark cisa -r json --include-pass --fail-severity critical -o "$CDXV_OUT" \
        && "$PY" scripts/check_cdx_validate.py "$CDXV_OUT"; } >/tmp/ci_cdxv.log 2>&1 \
      && ok "cdx-validate's CISA scorecard of the CBOM is the expected one, control by control" \
      || { bad "cdx-validate's CISA scorecard"; tail -12 /tmp/ci_cdxv.log; }
  fi
elif [ "${QSH_REQUIRE_CDX_VALIDATE:-}" = "1" ]; then
  bad "cdx-validate: QSH_REQUIRE_CDX_VALIDATE=1, and QSH_CDX_VALIDATE is not set"
else
  echo "  SKIP  cdx-validate: set QSH_CDX_VALIDATE to run it here (a skip, not a pass; CI runs it)"
fi

step "11f/18 The Python walkthrough's record and its notebook"
# In its own environment: it needs marimo, which the project's lock file does not carry. A new one each run: the step
# reused /tmp/ci_walkthrough_venv until 2026-11-20, when the system's ten-day /tmp clean-up (systemd-tmpfiles,
# `Q /tmp 1777 root root 10d`) had removed pip's modules from it and left their directories and metadata, so
# `python -m venv` on that path kept a pip that could not start. Each is removed after the step (2026-11-23): left
# behind, they had grown to 22 directories and 5.6 GB.
WT_VENV=$(mktemp -d /tmp/ci_walkthrough_venv.XXXXXX)
$PY scripts/build_walkthrough.py --check >/tmp/ci_walkthrough.log 2>&1 \
  && python3.12 -m venv "$WT_VENV" >>/tmp/ci_walkthrough.log 2>&1 \
  && "$WT_VENV/bin/pip" install --quiet --require-hashes -r walkthroughs/requirements.lock >>/tmp/ci_walkthrough.log 2>&1 \
  && "$WT_VENV/bin/python" walkthroughs/nidd_copies.py >>/tmp/ci_walkthrough.log 2>&1 \
  && ok "the walkthrough's record is consistent and its notebook runs" || { bad "the walkthrough"; tail -8 /tmp/ci_walkthrough.log; }
case "$WT_VENV" in /tmp/ci_walkthrough_venv.?*) rm -rf -- "$WT_VENV" ;; esac

step "12/18 Hybrid-KEM combiner parity (Python vectors vs the browser module)"
(cd web && npm run --silent check:combiner && npm run --silent check:mcp-envelope) \
  && ok "combiner parity, MCP request parity and the AI-generated record" \
  || bad "backend and browser derive different session keys"

step "13/18 combiner vectors regenerated from the Python side"
# The gate above reproduces the COMMITTED vectors, so it stays green against stale bytes when Python
# changed and nobody regenerated. This is the other direction - the mechanism gate 2 uses for
# config.defaults.json.
#
# It is a separate step here because CI's copy was originally placed in the Node job, where `python`
# is not installed: it failed with ModuleNotFoundError the first time it ever ran, a round after
# being written. Locally the venv is always present, so this script would have gone on saying PASS
# while CI could only ever say FAIL. That asymmetry is what this file's header is about, and a gate
# nobody has watched run has an unknown result rather than a good one.
# Same fix as gate 2, and it matters MORE here. `check_hybrid_combiner.mjs` reproduces the COMMITTED
# bytes by design, so this vector file is the only artefact holding the Python and browser combiners
# to one session key. A `_combine` change applied to `hybrid_kem.py` and the binding test but missed
# in this exporter leaves the vectors stale and both gates green.
# Two artefacts now, for the same reason: each pins a browser reimplementation to the Python that
# owns the quantity. `qrng_cutoffs.json` was added in Round 55 after `adaptiveProportionCutoff`
# shipped a uniform +1 at every entropy with nothing able to see it - the only assertion in the
# repo was a single correct spot check on the SIBLING function.
vec_fail=0
for gen in scripts/export_combiner_vectors.py scripts/export_qrng_cutoffs.py scripts/export_mcp_vectors.py; do
  if ! "$PY" "$gen" >/tmp/ci_export_vectors.log 2>&1; then
    bad "$gen FAILED - its artefact was not regenerated, so the diff below proves nothing"
    tail -15 /tmp/ci_export_vectors.log
    vec_fail=1
  fi
done
if [ "$vec_fail" = "0" ]; then
  if git diff --quiet -- web/scripts/vectors/hybrid_combiner_vectors.json web/scripts/vectors/qrng_cutoffs.json web/scripts/vectors/mcp_envelope_vectors.json; then
    ok "vectors in sync with the Python combiners, the SP 800-90B cutoffs and the MCP messages"
  else
    bad "a generated vector file is stale - commit the regenerated file(s)"
    git diff --stat -- web/scripts/vectors/
  fi
fi

step "14/18 QCNN cost metrics at EVERY site that claims the backend"
# Structural, not another careful read. The latency was added to the private_inference call site and
# not to the qml_ids one, so telecom reported `primary_inference_backend = qcnn-trained` with no
# latency while two checklist rows asserted it renders on every such page. tsc, the suite and all
# thirteen gates above were green; the deployed telecom page said "inference not run".
#
# Fourth instance of one-fix-to-one-of-two-twins in this repository: the combiner length tag, the ITS
# combiner PRG, the federated mask round index, and this. The relation between two well-formed
# branches is what no type checker can see.
( cd web && npm run --silent check:qcnn-metrics >/tmp/ci_qcnnm.log 2>&1 ) \
  && ok "qcnn cost metrics at every claiming site" \
  || { bad "a qcnn-trained site omits its cost metrics"; tail -6 /tmp/ci_qcnnm.log; }

step "15/18 a model's output becomes a probability before it is binned as one"
# The reliability chart binned column 1 of the raw output as P(positive). The medical models emit
# logits, so every medical page drew a calibration chart of logits ("predicted -5.471") while tsc,
# the build and the argmax verdict were green. Round 74.
( cd web && npm run --silent check:calibration >/tmp/ci_calib.log 2>&1 ) \
  && ok "outputs converted by their declared kind; non-probabilities refused" \
  || { bad "a model output is binned as a probability without conversion"; tail -6 /tmp/ci_calib.log; }

step "16/18 the local-only checklist gates are actually running"
# THE GATE ON THE GATES. private/browser-verification-checklist.md is never published (git ignores
# private/, the one folder .gitignore names) - so the four tests that read it (prefix legend, WS index, CI1 step numbering, prose
# counts) SKIP in CI and in every clone. Measured on a fresh `git archive` checkout: four skips, and
# `pytest -q` still prints PASS. Their green tick in CI means only that the file was absent.
#
# This machine is therefore the only place those invariants are enforced, which makes a missing or
# renamed checklist here indistinguishable from four passing checks. That is the same
# scope-measured-on-one-side defect this project keeps finding, applied to its own enforcement point.
if [ -f private/browser-verification-checklist.md ]; then
  # CAPTURE ONCE AND TEST THREE THINGS: pytest's exit status, that no test SKIPPED, and that the
  # expected number of tests actually RAN. The previous form piped pytest straight into `grep -c`
  # wrapped in `|| true`, so only the skip count survived and pytest's status was thrown away.
  # Seeded by deleting `tests/test_checklist_prefix_legend.py`: pytest exits 4 (file not found), the
  # skip count is 0, and the gate printed "its four gates ran here". Nothing else in the repo names
  # those four paths, so a rename would have silently removed four invariants.
  #
  # The RUN COUNT is the load-bearing half: a deleted file produces 0 skips exactly like a clean run,
  # and only a floor on how many tests executed distinguishes them. Counted from the progress line
  # (`-q` prints one status character per test and no "N passed" summary under this project's
  # addopts), so the count is of characters pytest emitted rather than of a message it might reword.
  cl_out=$("$PY" -m pytest tests/test_checklist_prefix_legend.py tests/test_checklist_ws_index.py \
             tests/test_ci_local_step_numbering.py tests/test_checklist_prose_counts.py \
             -q -p no:warnings 2>&1); cl_rc=$?
  cl_skipped=$(printf '%s' "$cl_out" | grep -c "LOCAL-ONLY GATE, SKIPPED" || true)
  cl_ran=$(printf '%s\n' "$cl_out" | grep -oE '^[.sxFE]+ +\[100%\]' | tr -cd '.sxFE' | wc -c)
  if [ "$cl_rc" -ne 0 ]; then
    bad "the checklist gates did not run cleanly (pytest exit $cl_rc) - a missing or renamed file exits 4 and is otherwise indistinguishable from zero skips"
    printf '%s\n' "$cl_out" | tail -12
  elif [ "${cl_skipped:-0}" != "0" ]; then
    bad "the checklist gates skipped ON THIS MACHINE - they enforce nothing anywhere"
  elif [ "${cl_ran:-0}" -lt 11 ]; then
    bad "only ${cl_ran:-0} checklist gate tests ran, expected at least 11 - a deleted file reports 0 skips exactly like a clean run"
  else
    ok "checklist present; its four gates ran here ($cl_ran tests; they cannot run anywhere else)"
  fi
else
  bad "private/browser-verification-checklist.md is missing; four invariants now enforce nothing, here or in CI"
fi

step "17/18 this machine's own local gates, if it has any"
# QSH_LOCAL_GATES (in the git-ignored .env.demo) names an executable that checks what only this machine
# can see. A clone has none, and CI cannot run it. Its exit status counts like any other gate's.
LOCAL_GATES=$( (set -a; [ -f .env.demo ] && . ./.env.demo >/dev/null 2>&1; set +a; printf '%s' "${QSH_LOCAL_GATES:-}") )
if [ -z "$LOCAL_GATES" ]; then
  ok "no local gates on this machine"
elif "$LOCAL_GATES" >/tmp/ci_local_gates.log 2>&1; then
  ok "local gates passed"
else
  bad "local gates failed"; tail -5 /tmp/ci_local_gates.log
fi


step "18/18 the OpenFHE bootstrap test CI runs and this script deselected"
# THE ONLY BLOCKING CI JOB THIS SCRIPT HAD NO COUNTERPART FOR, and it exists because of a decision
# whose own reopen condition has now been met.
#
# `.github/workflows/ci.yml` runs the `@pytest.mark.slow` OpenFHE bootstrap test with
# QSH_REQUIRE_OPENFHE_BOOTSTRAP=1 on ubuntu-24.04. Step 1 here deselects it via -m "not slow", so
# this script's header claim that it runs every blocking gate was false for that one job. Nothing
# anywhere compared ci_local's step set against ci.yml's blocking set.
#
# `docs/deliverable-verification.md` records the deselection as a deliberate workaround for an
# OpenFHE SIGSEGV inside EvalBootstrapSetup on AlmaLinux 9.7, and states its own reopen condition:
# "Reopens if the crash stops reproducing on the pinned OpenFHE version on EL9". Measured on this
# EL9 host 2026-08-22, three consecutive runs with the escape hatch removed: 16.85s, 16.05s, 16.82s,
# all exit 0. The crash does not reproduce. So the condition is met and the test runs here too.
#
# Kept as its own step rather than folded into step 1 because it needs the env var and because a
# regression here is a HOST fact worth naming separately - if EL9 starts segfaulting again this line
# says which platform changed.
if QSH_REQUIRE_OPENFHE_BOOTSTRAP=1 "$PY" -m pytest -m slow -k bootstrap -q -p no:warnings \
     >/tmp/ci_openfhe.log 2>&1; then
  ok "OpenFHE bootstrap (the slow test CI runs and step 1 deselects)"
else
  bad "OpenFHE bootstrap FAILED here - if this is the EL9 EvalBootstrapSetup SIGSEGV returning, say so in the register rather than deleting this step"
  tail -15 /tmp/ci_openfhe.log
fi

printf '\n=== advisory (not blocking in CI, printed so it is driven down deliberately) ===\n'
"$PY" -m ruff check src tests api scripts --output-format=concise 2>/dev/null | tail -3

if [ "$fail" -eq 0 ]; then
  printf '\nALL BLOCKING CI GATES PASS\n'; exit 0
else
  printf '\nAT LEAST ONE BLOCKING CI GATE FAILS - do not push and call it green\n'; exit 1
fi
