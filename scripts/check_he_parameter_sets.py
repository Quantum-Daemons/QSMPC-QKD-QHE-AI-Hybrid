#!/usr/bin/env python3
"""Every SEAL parameter set the page ships against the Homomorphic Encryption Standard and the depth it must carry
(Round 86, batch 16: the owner's check of the models against MPC and FHE practice).

The sets are read where the page reads them: the CKKS block of web/src/lib/config.defaults.json, every `ckks` block in
the page's data files and the models' weights files, the three constants the TypeScript modules declare (the QCNN
tree's CKKS set, the federated aggregation's set, the BFV meter's), and the threshold tier's Lattigo sets in its Go
source (wasm/qsh-fedthresh: the aggregation settings and the lending committee's). For each: the modulus's total bits
against the Standard's 128-bit bounds for a ternary secret, classical and post-quantum, and against the 2025 security
guidelines' classical table (Bossuat et al.; added 2026-11-30); the rescaling levels against the multiplicative depth of
the networks that use it; and the first prime's bits above the scale, the headroom for a decrypted value. Only the
weights files git tracks are read (from 2026-12-01): a model the public repository does not hold ships no set, and a
file left on one machine must not make that machine's record differ from CI's. Writes
docs/measurements/he-parameter-sets-<date>.json, or with --check only checks.

    python scripts/check_he_parameter_sets.py [--check]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# Albrecht et al., "Homomorphic Encryption Standard" (v1.1 as homomorphicencryption.org serves it, dated 2019-01-07),
# the (-1, 1) secret distribution at security level 128: Table 1 (cost model BKZ.sieve, classical; page 30 of the
# PDF) and Table 2 (BKZ.qsieve, post-quantum; page 32). Read on 2026-11-29. SEAL's default tc128 refuses a modulus
# above the classical column, so the page cannot ship one; the post-quantum column is the stricter test.
LOGQ_128_CLASSICAL = {1024: 27, 2048: 54, 4096: 109, 8192: 218, 16384: 438, 32768: 881}
LOGQ_128_POST_QUANTUM = {1024: 25, 2048: 51, 4096: 101, 8192: 202, 16384: 411, 32768: 827}
# Bossuat et al., "Security Guidelines for Implementing Homomorphic Encryption", IACR Communications in Cryptology 1(4),
# published 2025-01-13, doi:10.62056/anxra69p1: Table 5.2 (p. 13 of the CiC PDF), the largest log2 q for q = PQ, a
# uniform ternary secret, Gaussian error sigma = 3.19, category 128. The estimates are classical only: the Lattice
# Estimator at commit 8f1ff7e (2024-08-27), cost model RC.MATZOV, primal_usvp, primal_bdd, hybrid_bdd (N up to 2^14)
# and hybrid_dual (Sections 4.3 and 5.1). The paper removed its quantum-sieving tables (Section 4.3.1), so for these
# sets the post-quantum column above stays the stricter test. Read on 2026-11-30.
LOGQ_128_GUIDELINES_2025 = {1024: 26, 2048: 53, 4096: 106, 8192: 214, 16384: 430, 32768: 868}
# Rescalings a square network needs: its first layer (a linear map or a convolution, batch normalisation folded in),
# the square, and its last layer, each followed by one rescale.
DEPTH_BY_KIND = {"dense-bn-square-dense": 3, "cnn-1conv-square-1dense": 3, "cnn3d-1conv-square-1dense": 3}


def _set(where: str, scheme: str, n: int, bits: list[int], scale: int | None, needs: int | None, used_by: str,
         rescaling: bool = True) -> dict:
    """`rescaling`: a SEAL CKKS chain (one data prime, the levels, one special prime). The Lattigo sets carry no special
    prime and are used without rescaling, so for them no level count is claimed and the headroom is Q's bits less the
    scale's."""
    total = int(sum(bits))
    levels = len(bits) - 2 if scheme == "CKKS" and rescaling else None
    return {"where": where, "scheme": scheme, "N": n, "coeff_mod_bits": bits, "total_bits": total,
            "bound_classical": LOGQ_128_CLASSICAL[n], "bound_post_quantum": LOGQ_128_POST_QUANTUM[n],
            "within_classical": total <= LOGQ_128_CLASSICAL[n], "within_post_quantum": total <= LOGQ_128_POST_QUANTUM[n],
            "margin_post_quantum_bits": LOGQ_128_POST_QUANTUM[n] - total,
            "bound_guidelines_2025": LOGQ_128_GUIDELINES_2025[n], "within_guidelines_2025": total <= LOGQ_128_GUIDELINES_2025[n],
            "margin_guidelines_2025_bits": LOGQ_128_GUIDELINES_2025[n] - total, "scale_bits": scale, "levels": levels,
            "depth_needed": needs, "levels_cover_depth": None if needs is None else levels is not None and levels >= needs,
            "first_prime_headroom_bits": None if scale is None or not rescaling else bits[0] - scale,
            "q_minus_scale_bits": None if scale is None or rescaling else total - scale, "used_by": used_by}


def _ckks_blocks(x, path: str):
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "ckks" and isinstance(v, dict):
                for name, p in v.items():
                    if isinstance(p, dict) and {"N", "coeff_mod_bits"} <= set(p):
                        yield f"{path}.ckks.{name}", p
            else:
                yield from _ckks_blocks(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _ckks_blocks(v, f"{path}[{i}]")


def _kind(doc) -> str | None:
    if isinstance(doc, dict):
        if isinstance(doc.get("kind"), str):
            return doc["kind"]
        if isinstance(doc.get("weights"), dict):
            return _kind(doc["weights"])
    return None


def _ts_constant(path: Path, pattern: str) -> re.Match:
    m = re.search(pattern, path.read_text(encoding="utf-8"))
    if m is None:
        raise SystemExit(f"{path.relative_to(REPO)} no longer declares the parameter set this check reads: update the check")
    return m


def collect() -> list[dict]:
    sets = []
    cfg_path = REPO / "web" / "src" / "lib" / "config.defaults.json"
    cfg = json.loads(cfg_path.read_text())
    f = cfg["fhe"]
    sets.append(_set("web/src/lib/config.defaults.json fhe", "CKKS", f["poly_modulus_degree"], f["coeff_mod_bit_sizes"],
                     f["global_scale_bits"], 1, "the linear CKKS path (clientFHE.ts) and the hybrid CNN's head (clientHybridCnn.ts)"))
    for where, p in _ckks_blocks(cfg, "web/src/lib/config.defaults.json"):
        sets.append(_set(where, "CKKS", p["N"], p["coeff_mod_bits"], p.get("scale_bits"), 3, "a square network's CKKS path"))
    # Tracked weights files only: the two BUSI-crop students' (private on the Hub; BUSI's authors publish no licence) are
    # untracked since 2026-12-01 and stay on the machine that exported them.
    tracked = subprocess.run(["git", "ls-files", "-z", "--", "models/*/weights.json"], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout.split("\0")
    files = sorted((REPO / "web" / "public" / "data").rglob("*.json")) + sorted(
        REPO / f for f in tracked if f and f.count("/") == 2)
    for path in files:
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        kind = _kind(doc)
        for where, p in _ckks_blocks(doc, str(path.relative_to(REPO))):
            needs = DEPTH_BY_KIND.get(kind) if kind else None
            if kind and needs is None:
                raise SystemExit(f"{where}: a CKKS set for kind {kind!r}, whose depth this check does not know: add it")
            sets.append(_set(where, "CKKS", p["N"], p["coeff_mod_bits"], p.get("scale_bits"), needs, kind or "unstated"))
    lib = REPO / "web" / "src" / "lib"
    m = _ts_constant(lib / "clientQcnnTreeCkks.ts",
                     r"TREE_CKKS: TreeCkksParams = \{ N: (\d+), coeff_mod_bits: \[([\d, ]+)\], scale_bits: (\d+) \}")
    sets.append(_set("web/src/lib/clientQcnnTreeCkks.ts TREE_CKKS", "CKKS", int(m.group(1)),
                     [int(b) for b in m.group(2).split(",")], int(m.group(3)), None,
                     "the QCNN tree under CKKS; the module refuses a circuit needing more than its levels (two per stage)"))
    m = _ts_constant(lib / "clientFedAgg.ts", r"CoeffModulus\.Create\((\d+), Int32Array\.from\(\[([\d, ]+)\]\)\)")
    sets.append(_set("web/src/lib/clientFedAgg.ts", "CKKS", int(m.group(1)), [int(b) for b in m.group(2).split(",")], None,
                     None, "the federated aggregation's CKKS sums"))
    n = int(_ts_constant(lib / "bfvMeter.ts", r"BFV_DEMO = \{ N: (\d+),").group(1))
    bits = [int(b) for b in _ts_constant(lib / "bfvMeter.ts", r"BFV_DEMO_COEFF_BITS = \[([\d, ]+)\]").group(1).split(",")]
    sets.append(_set("web/src/lib/bfvMeter.ts BFV_DEMO", "BFV", n, bits, None, None, "the BFV noise-budget meter"))
    go = REPO / "wasm" / "qsh-fedthresh" / "agg"
    found = re.findall(r'"([a-z0-9-]+)": \{Kind: "[a-z0-9-]+", Scheme: "(CKKS|BGV)", LogN: (\d+), LogQ: \[\]int\{([\d, ]+)\}'
                       r'(?:, LogScale: (\d+))?', (go / "agg.go").read_text(encoding="utf-8"))
    if not found:
        raise SystemExit("wasm/qsh-fedthresh/agg/agg.go no longer declares the settings this check reads: update the check")
    for name, scheme, log_n, qs, scale in found:
        sets.append(_set(f"wasm/qsh-fedthresh/agg/agg.go {name}", scheme, 2 ** int(log_n), [int(b) for b in qs.split(",")],
                         int(scale) if scale else None, None, "the threshold tier's aggregation (Lattigo v6.2.0)",
                         rescaling=False))
    log_n = int(_ts_constant(go / "committee.go", r"CommitteeLogN\s+= (\d+)").group(1))
    qs = _ts_constant(go / "committee.go", r"CommitteeLogQ = \[\]int\{([\d, ]+)\}").group(1)
    sets.append(_set("wasm/qsh-fedthresh/agg/committee.go CommitteeLogQ", "BGV", 2 ** log_n, [int(b) for b in qs.split(",")],
                     None, None, "the lending committee's threshold BGV (Lattigo v6.2.0)", rescaling=False))
    return sets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="check only; exit 1 if a set breaks a bound or its depth")
    args = ap.parse_args()
    sets = collect()
    bad = [s for s in sets if not s["within_post_quantum"] or not s["within_guidelines_2025"]
           or s["levels_cover_depth"] is False]
    for s in sets:
        print(f"{s['where']}: {s['scheme']} N={s['N']} {s['total_bits']} bits (post-quantum bound {s['bound_post_quantum']}), "
              f"levels {s['levels']}, depth needed {s['depth_needed']}", flush=True)
    if bad:
        print(f"{len(bad)} set(s) break a bound or their depth", file=sys.stderr)
        return 1
    if args.check:
        return 0
    distinct = sorted({(s["scheme"], s["N"], tuple(s["coeff_mod_bits"])) for s in sets})
    record = {"standard": {"title": "Homomorphic Encryption Standard", "version": "v1.1, dated 2019-01-07",
                           "tables": "Table 1 (BKZ.sieve) p. 30 and Table 2 (BKZ.qsieve) p. 32, secret (-1, 1), level 128",
                           "read": "2026-11-29"},
              "guidelines": {"title": "Security Guidelines for Implementing Homomorphic Encryption",
                             "authors": "Bossuat et al.", "venue": "IACR Communications in Cryptology 1(4)",
                             "published": "2025-01-13", "doi": "10.62056/anxra69p1",
                             "table": "Table 5.2, p. 13, log2 q for q = PQ, uniform ternary secret, sigma 3.19, category 128",
                             "cost_model": "classical only: Lattice Estimator commit 8f1ff7e (2024-08-27), RC.MATZOV",
                             "read": "2026-11-30"},
              "sets": sets, "distinct_sets": len(distinct),
              "all_within_classical": all(s["within_classical"] for s in sets),
              "all_within_post_quantum": all(s["within_post_quantum"] for s in sets),
              "all_within_guidelines_2025": all(s["within_guidelines_2025"] for s in sets),
              "smallest_margin_guidelines_2025_bits": min(s["margin_guidelines_2025_bits"] for s in sets),
              "all_levels_cover_depth": all(s["levels_cover_depth"] is not False for s in sets)}
    out = REPO / "docs" / "measurements" / f"he-parameter-sets-{date.today().isoformat()}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
