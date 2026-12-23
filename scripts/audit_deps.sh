#!/bin/sh
# Checks every locked dependency against the published advisories, and fails on any. The same script
# runs locally and in .github/workflows/audit.yml (daily, and whenever a manifest, a lockfile or the
# policy changes), so the two cannot drift apart.
#
#   bash scripts/audit_deps.sh          every check
#   bash scripts/audit_deps.sh npm      web/: npm audit, development tooling included
#   bash scripts/audit_deps.sh rust     wasm/qsh-mpc: cargo-deny, advisories and sources
#   bash scripts/audit_deps.sh seal     web/: the locked node-seal is still npm's newest
#   bash scripts/audit_deps.sh polytune upstream Polytune: its protocol source and the two issues that bear on this project
#   bash scripts/audit_deps.sh python   requirements.lock: pip-audit against the versions and hashes it names
#
# npm audit and the node-seal check need Node and network access. The Rust check needs Docker and network access, and
# installs nothing on the host: it runs in the same digest-pinned Rust image as the web image's wasm
# stage, as the calling user, with cargo-deny and its advisory database cached in
# wasm/qsh-mpc/.cargo-home (gitignored, kept out of the Docker context).
#
# AUDIT_WEB_DIR points the npm check at another project, which is how its failure path is checked.
set -eu
cd "$(dirname "$0")/.."

RUST_IMAGE=rust:1.99.1-bookworm@sha256:48b7f435b8fc6378ce43b44f15e3a47fd8919b2825f835c39bd4bd3da50af5b8
CARGO_DENY=0.20.2
PIP_AUDIT=2.10.1

audit_npm() {
  # No --omit=dev: the dev server and the build tooling run on developer machines and in CI, and
  # Round 59 counted them on purpose. info is the lowest level, so any advisory fails, unless
  # scripts/npm_audit_ignore.json lets it through, within the terms scripts/npm_audit_filter.mjs checks
  # (Round 86: one entry, the disputed picomatch advisory that no release fixes).
  npm_audit "${AUDIT_WEB_DIR:-web}"
  npm_audit docker/mcp-fs
}

npm_audit() {
  report=$(cd "$1" && npm audit --audit-level=info --json) && return 0
  printf '%s' "$report" | node scripts/npm_audit_filter.mjs "$1" && return 0
  (cd "$1" && npm audit --audit-level=info) || true
  return 1
}

audit_seal() {
  # Round 86 (review PI-2). The browser's CKKS was node-seal 7.0.0, Microsoft SEAL 4.1.2, behind SEAL 4.4.0's "Critical
  # security update"; since batch 36 it is node-seal 7.1.0 (2026-12-05), SEAL 4.7.3, upstream's newest (2026-11-28).
  # No advisory names SEAL, so npm audit passes whatever SEAL is bundled; this check is what notices a release.
  # It fails whenever npm's newest node-seal is not the locked one, so the
  # release cannot pass unseen: upgrade web/, rerun the CKKS tests, and update the residual risk in
  # docs/threat-model.md. AUDIT_WEB_DIR and NPM_VIEW (the command that prints npm's newest version)
  # are how its failure path is checked.
  dir="${AUDIT_WEB_DIR:-web}"
  locked=$(node -e "const l=require(require('path').resolve(process.argv[1], 'package-lock.json'));
    process.stdout.write((l.packages['node_modules/node-seal']||{}).version||'')" "$dir")
  newest=$(${NPM_VIEW:-npm view node-seal version})
  if [ -z "$locked" ] || [ -z "$newest" ]; then
    echo "node-seal: could not read the locked version ($locked) or npm's newest ($newest)" >&2
    return 1
  fi
  if [ "$locked" != "$newest" ]; then
    echo "node-seal $newest is published and $locked is locked: upgrade web/, rerun" \
      "tests/test_r84_medtel_ckks_decrypts_only_outputs.py and tests/test_r86_private_inference_review.py," \
      "and update the SEAL residual risk in docs/threat-model.md" >&2
    return 1
  fi
  echo "node-seal: $locked is locked and is npm's newest"
}

audit_polytune() {
  # Round 86 (audit item D3). The crate is pinned, and tests/test_the_polytune_integration_reports_what_happened.py fires
  # when the pin moves. Nothing noticed upstream moving, or an answer on the issues docs/threat-model.md waits on: #63,
  # the KOS consistency check, where a question was posted on 2026-10-29, and #100, the AesRng construction. Fails when
  # either issue changes, or when protocol source changes past the pin. Dependency bumps and CI files do not count.
  # POLYTUNE_API (a command taking the GitHub API path and printing JSON) is how its failure path is checked.
  rev=$(sed -n 's/^polytune = .*rev = "\([0-9a-f]\{40\}\)".*/\1/p' wasm/qsh-mpc/Cargo.toml)
  [ -n "$rev" ] || { echo "polytune: no pinned rev in wasm/qsh-mpc/Cargo.toml" >&2; return 1; }
  api=${POLYTUNE_API:-polytune_api}
  # The responses go to files, not environment variables: on 2026-11-23 the compare past the pin was 139,155 bytes,
  # over Linux's 131,072-byte limit on one environment string, and node never started ("Argument list too long").
  dir=$(mktemp -d) || return 1
  if ! { $api "repos/sine-fdn/polytune/issues/63" > "$dir/issue63.json" \
         && $api "repos/sine-fdn/polytune/issues/100" > "$dir/issue100.json" \
         && $api "repos/sine-fdn/polytune/compare/$rev...main" > "$dir/compare.json"; }; then
    rm -rf "$dir"; return 1
  fi
  status=0
  POLYTUNE_JSON=$dir node -e '
    const fs = require("fs"), path = require("path");
    const read = (name) => JSON.parse(fs.readFileSync(path.join(process.env.POLYTUNE_JSON, name), "utf8"));
    // The comment counts read on 2026-11-09. A new one is what this exists to catch.
    const seen = { 63: 2, 100: 0 };
    const problems = [];
    for (const n of [63, 100]) {
      const i = read(`issue${n}.json`);
      if (i.state !== "open" || i.comments !== seen[n])
        problems.push(`issue #${n} is ${i.state} with ${i.comments} comments, and ${seen[n]} comments on an open issue were last read`);
    }
    const c = read("compare.json");
    // Source past the pin that was read and found to leave the protocol as it was, keyed by the blob SHA the file had
    // at upstream main when it was read: any later change to the file gives a new SHA, and the watch fails again.
    // No apostrophes in this script: it is one single-quoted shell word.
    // 2026-11-24: d0921018 (wide 1.5.0 to 1.7.1) rewrote `*v = *v << 1` as `*v <<= 1` in the portable bit-matrix
    // transpose of the OT extension; the pin stayed and this map passed that file at the blob that was read.
    // 2026-12-03: d1cd5a65 changed src/mpc/protocol.rs to reject a missing output-wire share (GHSA-49vp-5r6p-c323), and
    // the pin moved to 0ceb86e7, past both. docs/threat-model.md records both. The entry stays: portable.rs is that blob
    // at the new pin too, so it matches nothing until upstream changes the file again, which gives a new blob and fails.
    // 2026-12-10: cfd61f88 (#614) changed src/mpc/protocol.rs to return errors where bytes from another party made it
    // panic, and the pin moved to cfd61f88. portable.rs is still that blob there.
    // 2026-12-11: 22b0a079 (#615) added length checks to src/mpc/faand.rs and src/ot_core/alsz.rs, and the pin
    // moved to 22b0a079. portable.rs is still that blob there.
    // 2026-12-22: 7ac4dcaf and b58612a4 fixed GHSA-mvg7-qwxc-vjfp and GHSA-f86q-mw4q-ch77 (aShare consistency checks
    // in src/mpc/faand.rs, 0.2.0-alpha.6), and the pin moved to 8dc3ae2e (upstream main past PR #627).
    const reviewed = { "src/transpose/portable.rs": "1c706c121d13cf93153df990e0bb6a08c63ee62f" };
    // Protocol source: Rust under src/ of the crate or of a member crate, except the test utilities.
    const source = (c.files || [])
      .filter((f) => /(^|\/)src\/.*\.rs$/.test(f.filename) && !f.filename.startsWith("crates/polytune-test-utils/")
                     && reviewed[f.filename] !== f.sha)
      .map((f) => f.filename);
    if (source.length) problems.push(`protocol source changed past the pin: ${source.join(", ")}`);
    if (problems.length) {
      console.error("polytune upstream needs a review:\n  " + problems.join("\n  ") +
        "\nRead it, update docs/threat-model.md, then update the counts here or the pin and REVIEWED_POLYTUNE_REV.");
      process.exit(1);
    }
    console.log(`polytune: ${c.ahead_by} commits past the pin, no unread protocol source among them; issues #63 and #100 unchanged`);
  ' || status=$?
  rm -rf "$dir"
  return "$status"
}

polytune_api() {
  curl -fsSL -H 'Accept: application/vnd.github+json' ${GH_TOKEN:+-H "Authorization: Bearer $GH_TOKEN"} "https://api.github.com/$1"
}

audit_rust() {
  # Policy in wasm/qsh-mpc/deny.toml: every advisory fails (vulnerability, unsound, unmaintained,
  # yanked) unless it is ignored there with its reason, and only crates.io and the pinned Polytune
  # repository may supply crates.
  mkdir -p wasm/qsh-mpc/.cargo-home
  docker run --rm -u "$(id -u):$(id -g)" \
    -v "$PWD/wasm/qsh-mpc":/work -w /work \
    -e CARGO_HOME=/work/.cargo-home -e HOME=/tmp -e CARGO_BUILD_JOBS="${CARGO_JOBS:-2}" \
    "$RUST_IMAGE" sh -c "
      cargo install --locked --quiet cargo-deny@$CARGO_DENY &&
      /work/.cargo-home/bin/cargo-deny --color never check advisories sources"
}

pip_audit_check() {
  # $1 is the pip-audit venv; the rest are passed to pip-audit after --disable-pip. A failing run is handed to
  # scripts/pip_audit_filter.py only after pip-audit reports it, and pip-audit's own table is printed if the filter
  # also fails (Round 86, 2026-12-22: scripts/pip_audit_ignore.json).
  dir=$1
  shift
  report=$("$dir/bin/pip-audit" --disable-pip --format json "$@") && return 0
  printf '%s' "$report" | python3 scripts/pip_audit_filter.py requirements.lock && return 0
  "$dir/bin/pip-audit" --disable-pip "$@" || true
  return 1
}

audit_python() {
  # What the image and CI install, not what the floors would resolve to today. --disable-pip: the lock is complete.
  venv=$(mktemp -d)
  # pip-audit needs a newer Python than some systems' python3 (AlmaLinux 9's is 3.9).
  "$(command -v python3.12 || command -v python3)" -m venv "$venv"
  "$venv/bin/pip" install --quiet "pip-audit==$PIP_AUDIT"
  pip_audit_check "$venv" --require-hashes -r requirements.lock
  # torch and torchvision carry a +cpu local version, which PyPI's advisory lookup skips with only a note, so they are
  # asked about again under the public version they are built from.
  grep -E '^(torch|torchvision)==' requirements.lock | sed -E 's/\+cpu.*//' > "$venv/plain.txt"
  pip_audit_check "$venv" --no-deps -r "$venv/plain.txt"
  rm -rf "$venv"
}

case "${1:-all}" in
  npm) audit_npm ;;
  python) audit_python ;;
  rust) audit_rust ;;
  seal) audit_seal ;;
  polytune) audit_polytune ;;
  all) audit_npm && audit_seal && audit_polytune && audit_python && audit_rust ;;
  *) echo "usage: $0 [npm|rust|seal|polytune|python]" >&2; exit 2 ;;
esac
