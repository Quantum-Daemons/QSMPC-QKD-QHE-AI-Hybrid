"""The square networks' logits against what CKKS's last primes leave (scripts/certify_square_logit_bound.py, batch 27).

Each bound in the record is checked again here: a dense or 2D network's from its stored multipliers (D - Q must be
positive definite, and s + clip^2 tr(D) + p'(D-Q)^{-1}p must give the recorded value), the 3D student's by computing its
interval bound again. The quadratic forms are checked against a forward pass of each network, so the bound is a bound
on the network the page runs. The weights must be the ones the record was computed on, the chains must be SEAL's, and
the verdicts must follow from the numbers: finance, the 2D student and the 3D student fit their headroom for every
input in their box; telecom's network does not over its box under either set, which the record says rather than hides;
the encoder's head has no box, its inputs being unclipped.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs" / "measurements" / "square-network-logit-bounds-2026-12-04.json"
_spec = importlib.util.spec_from_file_location("certify", ROOT / "scripts" / "certify_square_logit_bound.py")
certify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(certify)

#: The chains node-seal builds for the two sets (read from SEAL itself: 7.0.0 on 2026-12-04, 7.1.0 on 2026-12-06, the same),
#: which the function must give and the installed node-seal must build.
NODE_SEAL_CHAINS = {
    (8192, (48, 34, 34, 34, 52)): ["281474976694273", "17179410433", "17179672577", "17179754497", "4503599627124737"],
    (16384, (60, 40, 40, 40, 60)): ["1152921504606683137", "1099507695617", "1099508121601", "1099510054913",
                                    "1152921504606748673"],
}


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads(RECORD.read_text())


def _load(net: dict) -> dict:
    return json.loads((ROOT / net["weights"]).read_text())


def test_the_record_is_of_the_shipped_weights(record) -> None:
    for key, net in record["networks"].items():
        assert hashlib.sha256((ROOT / net["weights"]).read_bytes()).hexdigest() == net["weights_sha256"], (
            f"{key}'s weights changed since the bound was computed: run scripts/certify_square_logit_bound.py --write")


def test_the_chain_is_seals(record) -> None:
    for (N, bits), chain in NODE_SEAL_CHAINS.items():
        assert [str(q) for q in certify.seal_chain(N, list(bits))] == chain
    for net in record["networks"].values():
        for st in net["sets"].values():
            h = certify.headroom(st["N"], st["coeff_mod_bits"], st["scale_bits"])
            assert h["chain"] == st["chain"]
            assert h["headroom"] == pytest.approx(st["headroom"], rel=1e-12)
    # The headroom of the two sets, as the record and the guard in clientFHESquareTabular.ts use them.
    assert certify.headroom(8192, [48, 34, 34, 34, 52], 34)["headroom"] == pytest.approx(8191.578133471243, rel=1e-12)
    assert certify.headroom(16384, [60, 40, 40, 40, 60], 40)["headroom"] == pytest.approx(524282.95314403245, rel=1e-12)


def test_the_installed_node_seal_builds_these_chains() -> None:
    """The constants above came from node-seal itself; this asks the installed node-seal again (Round 86, batch 36).

    Until batch 36 nothing here read the installed package, so an upgrade that changed SEAL's prime selection would have
    left these chains, and every headroom computed from them, describing a library the page no longer runs.
    """
    import os
    import shutil
    import subprocess

    web = Path(__file__).resolve().parents[1] / "web"
    entry = web / "node_modules" / "node-seal" / "dist" / "index_throws.js"
    if shutil.which("node") is None or not entry.exists():
        msg = "node or web/node_modules/node-seal absent; run `npm ci` in web/. This is a SKIP, not a pass."
        if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
    sets = [[N, list(bits)] for (N, bits) in NODE_SEAL_CHAINS]
    script = (f"const seal = await (await import({json.dumps(entry.as_uri())})).default();"
              f"const out = {json.dumps(sets)}.map(([N, b]) => {{ const v = seal.CoeffModulus.Create(N, Int32Array.from(b));"
              f" return Array.from({{ length: v.size() }}, (_, i) => v.get(i).value().toString()); }});"
              f"console.log(JSON.stringify(out));")
    r = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    built = json.loads(r.stdout)
    assert built == list(NODE_SEAL_CHAINS.values()), (
        "the installed node-seal builds other chains: recompute the headrooms and the record before trusting them")


def test_every_dense_bound_follows_from_its_multipliers(record) -> None:
    for key, net in record["networks"].items():
        if not net["layout"].startswith("dense") or not net["classes"]:
            continue
        d = _load(net)
        W1 = np.array(d["w1"], float); b1 = np.array(d["b1"], float)
        W2 = np.array(d["w2"], float); b2 = np.array(d["b2"], float)
        for r in net["classes"]:
            Q, p, s = certify.quadratic(W1, b1, W2[r["class"]], b2[r["class"]])
            up = certify.bound_from(Q, p, s, net["clip"], np.array(r["multipliers_upper"]))
            neg = certify.bound_from(-Q, -p, -s, net["clip"], np.array(r["multipliers_lower"]))
            assert up is not None and neg is not None, f"{key} class {r['class']}: D - Q is not positive definite"
            assert up == pytest.approx(r["upper"], rel=1e-9) and -neg == pytest.approx(r["lower"], rel=1e-9)
            assert r["attained_max"] <= r["upper"] + 1e-6 and r["attained_min"] >= r["lower"] - 1e-6
        # The witness row is in the box and attains what the record says, through the network itself.
        z = np.array(net["witness_row"]["z"])
        assert np.all(np.abs(z) <= net["clip"] + 1e-12)
        h = W1 @ z + b1
        logit = float(W2[net["witness_row"]["class"]] @ (h * h) + b2[net["witness_row"]["class"]])
        assert abs(logit) == pytest.approx(net["attained_largest_abs"], rel=1e-9)


def _conv2d_forward(d: dict, x: np.ndarray) -> np.ndarray:
    side = int(d["input"]["shape"][-1])
    W = np.array(d["conv"]["weight"], float)[:, 0]
    bc = np.array(d["conv"]["bias"], float)
    img = np.pad(x.reshape(side, side), 1)
    conv = np.stack([sum(W[c, di, dj] * img[di:di + side, dj:dj + side] for di in range(3) for dj in range(3)) + bc[c]
                     for c in range(W.shape[0])])
    sq = conv ** 2
    pooled = sq.reshape(W.shape[0], side // 2, 2, side // 2, 2).mean(axis=(2, 4)).reshape(-1)
    return np.array(d["dense"][0]["weight"], float) @ pooled + np.array(d["dense"][0]["bias"], float)


def test_the_2d_bound_follows_from_its_multipliers_and_is_of_the_network(record) -> None:
    net = record["networks"]["medical_fl.square_student"]
    d = _load(net)
    A, B, V, bd = certify.cnn2d_units(d)
    rng = np.random.default_rng(0)
    for x in rng.uniform(-1, 1, (3, A.shape[1])):
        h = A @ x + B
        assert np.allclose(V @ (h * h) + bd, _conv2d_forward(d, x), atol=1e-9)
    # The forward pass is the published network's: on the 156 test images its argmax scores the accuracy the
    # evaluation sample's graph is recorded at.
    ev = json.loads((ROOT / "models/medical_breastmnist_square_student/eval_sample.json").read_text())
    pred = [int(np.argmax(_conv2d_forward(d, np.array(x, float)))) for x in ev["samples"]]
    acc = float(np.mean(np.array(pred) == np.array(ev["labels"])))
    assert acc == pytest.approx(ev["expected"]["accuracy"], abs=1e-12)
    for r in net["classes"]:
        Q, p, s = certify.quadratic(A, B, V[r["class"]], bd[r["class"]])
        up = certify.bound_from(Q, p, s, 1.0, np.array(r["multipliers_upper"]))
        neg = certify.bound_from(-Q, -p, -s, 1.0, np.array(r["multipliers_lower"]))
        assert up == pytest.approx(r["upper"], rel=1e-9) and -neg == pytest.approx(r["lower"], rel=1e-9)


def _conv3d_forward(d: dict, x: np.ndarray) -> np.ndarray:
    W = np.array(d["conv"]["weight"], float)[:, 0]
    bc = np.array(d["conv"]["bias"], float)
    s = 28
    vol = np.pad(x.reshape(s, s, s), 1)
    conv = np.stack([sum(W[c, a, b, e] * vol[a:a + s, b:b + s, e:e + s] for a in range(3) for b in range(3) for e in range(3))
                     + bc[c] for c in range(W.shape[0])])
    pooled = (conv ** 2).reshape(W.shape[0], 14, 2, 14, 2, 14, 2).mean(axis=(2, 4, 6)).reshape(-1)
    return np.array(d["dense"][0]["weight"], float) @ pooled + np.array(d["dense"][0]["bias"], float)


def test_the_3d_interval_bound_is_recomputed_and_holds_on_inputs(record) -> None:
    net = record["networks"]["medical_fl.lidc_nodule3d_square_student"]
    d = _load(net)
    again = certify.cnn3d_interval(d)
    for mine, theirs in zip(again, net["classes"]):
        for k in ("upper", "lower", "sum_of_absolute_terms", "largest_voxel_product"):
            assert mine[k] == pytest.approx(theirs[k], rel=1e-12)
    # The forward pass is the published network's: it gives the float64 logits the evaluation sample records.
    ev = json.loads((ROOT / "models/medical_lidc_nodule3d_square_student/eval_sample.json").read_text())
    crops = [(np.frombuffer(base64.b64decode(b), np.uint8).astype(float) / 255 - 0.5) / 0.5 for b in ev["samples"]]
    for x, want in zip(crops, ev["expected"]["plain_logits"]):
        assert np.allclose(_conv3d_forward(d, x), want, atol=1e-9)
    rng = np.random.default_rng(1)
    for x in (*crops, rng.uniform(-1, 1, 28 ** 3), rng.choice([-1.0, 1.0], 28 ** 3), np.ones(28 ** 3)):
        out = _conv3d_forward(d, x)
        for r in net["classes"]:
            assert r["lower"] - 1e-6 <= out[r["class"]] <= r["upper"] + 1e-6


def test_the_verdicts_follow_from_the_numbers(record) -> None:
    nets = record["networks"]
    for key in ("finance_aml.square_student", "medical_fl.square_student", "medical_fl.lidc_nodule3d_square_student"):
        net = nets[key]
        for name, st in net["sets"].items():
            assert net["certified_largest_abs"] < st["headroom"], (key, name)
            assert net["verdict"][name] == "every input in the box fits"
    tel = nets["telecom_nidd.square_network"]
    for name, st in tel["sets"].items():
        # Not a loose bound: a row in the box attains more than the headroom.
        assert tel["attained_largest_abs"] > st["headroom"]
        assert tel["verdict"][name] == "not certified over the box"
    head = nets["medical_fl.encoder_square_head"]
    assert head["clip"] >= certify.UNCLIPPED and head["certified_largest_abs"] is None
    assert set(head["verdict"].values()) == {"not certified: its inputs are not clipped"}
    if "page_images_largest_abs_logit" in head:
        assert head["page_images_largest_abs_logit"] < min(st["headroom"] for st in head["sets"].values())


OVERFLOW = ROOT / "docs" / "measurements" / "square-network-overflow-check-2026-12-04.json"


def test_the_measured_wrap_arounds_are_what_the_headroom_predicts(record) -> None:
    """web/scripts/square_overflow_check.mjs ran the page's module on batches of one row in every slot: below the
    headroom the row decrypts within the page's rule; past it, the error is a whole multiple of twice the headroom."""
    o = json.loads(OVERFLOW.read_text())
    heads = {name: st["headroom"] for name, st in record["networks"]["telecom_nidd.square_network"]["sets"].items()}
    by = {(t["name"], t["set"]): t for t in o["trials"]}
    for t in o["trials"]:
        assert t["headroom"] == pytest.approx(heads[t["set"]], rel=1e-12)
        if t["rows_over_headroom"] == 0:
            assert t["largest_decryption_error"] < 1e-3 and t["decisions_changed"] == 0, t["name"]
    copies = [t for t in o["trials"] if t["rows_over_headroom"] == t["rows"]]
    assert len(copies) == 3
    for t in copies:
        k = t["errors_in_twice_the_headroom"]
        assert k >= 1 and abs(k - round(k)) < 1e-6, (t["name"], k)
    # The per-row check is sufficient, not necessary: telecom's own flows under A2 have rows past the headroom and still
    # decrypt, because the coefficients of a batch average its slots.
    page = by[("telecom: the page's own 2,048 held-out flows, one a slot", "A2")]
    assert page["rows_over_headroom"] > 0 and page["largest_decryption_error"] < 1e-3 and page["decisions_changed"] == 0
    # The finance row the bound allows decrypts; the same row through a last layer 1.5 times larger wraps.
    ok = by[("finance: the clip box's largest logit, in every slot", "A2")]
    assert ok["largest_plain_logit"] < 0.99 * heads["A2"] and ok["largest_decryption_error"] < 1e-3
