"""How large the square networks' logits can get under CKKS, against what the last primes leave (Round 86, batch 27).

The pages' square networks are depth three under CKKS: a plaintext-weight layer, a square, a plaintext-weight layer,
each followed by a rescale. After the third rescale only the first data primes are left, at a final scale s3 that SEAL
computes from the dropped primes. A decrypted coefficient is read modulo what is left, so the evaluation is correct only
while every coefficient of the result times s3 stays below half of it; before that rescale the bound is the same,
(what is left times the dropped prime) / (2 s2 2^s) = (what is left) / (2 s3). Every coefficient of an encoded vector is
at most its largest slot value (the inverse canonical embedding averages the slots), so a bound on every slot's value
bounds every batch, and the headroom is

    H = (product of the data primes the three rescales leave) / (2 s3).

THE NETWORKS.
- Dense, one row a slot (`web/src/lib/clientFHESquareTabular.ts`): finance's square network, telecom's 5G-NIDD square
  network, and the medical encoder's square head (R1b). Each logit is a quadratic form in the clipped inputs z,
  |z_i| <= clip: logit_c(z) = sum_k w2[c,k] (w1[k].z + b1[k])^2 + b2[c] = z'Qz + 2p'z + s. Before the last rescale a
  slot holds the same sum without the offset added after it (b2 and the units with no weight).
- The 2D square student (`clientFHESquare.ts`): a 3 x 3 convolution with padding 1 to four channels on 14 x 14 pixels
  in [-1, 1], a square, a 2 x 2 average pool and a dense layer, each image tiled so that its logit fills every slot. The
  same quadratic form over 196 inputs; before the last rescale a slot holds one weighted square.
- The 3D nodule student (`clientFHESquare3d.ts`): the same in three dimensions on 28^3 voxels in [-1, 1].

THE BOUND. For any diagonal D = diag(mu), mu >= 0, with D - Q positive definite, adding sum_i mu_i (c^2 - z_i^2) >= 0
and maximising over every z gives logit(z) <= s + c^2 tr(D) + p'(D - Q)^{-1} p on the box |z_i| <= c (weak Lagrangian
duality, whose best value is the Shor semidefinite bound). The multipliers come from a barrier Newton method; every
iterate whose D - Q is safely positive definite yields a valid bound and the smallest is kept, so the optimiser decides
how tight the bound is, never whether it holds. The record stores the multipliers, and
`tests/test_r86_square_logit_bound.py` checks each bound again from them. The 3D student's 21,952 inputs are too many
for that, so its bound is interval arithmetic: each squared convolution output lies in an interval found exactly from
its 27 taps, and the logit's bound is the sum of the weighted intervals; the sum of every term's absolute value bounds
every partial sum the evaluator forms. A network whose inputs are not clipped (the encoder's head) has no box to bound
over: the record says so, and the page's module refuses any row past the headroom before it encrypts.

THE OTHER SIDE. For the dense networks a coordinate-ascent search from seeded starts finds rows in the box near the
bound, kept as `witness_rows` for `web/scripts/square_overflow_check.mjs`, which runs them through the page's module.

THE PRIMES. SEAL's CoeffModulus::Create, as written here (the largest primes below 2^bits that are 1 mod 2N, handed out
from the smallest of a size), gives the chains node-seal builds for these sets (7.0.0 and 7.1.0 alike, read 2026-12-06); the test
compares them, and reads them from the installed node-seal too.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs" / "measurements" / "square-network-logit-bounds-2026-12-04.json"
SEED = 20261204
#: A clip this large is no clip: the encoder's head passes its standardised inputs through unclipped.
UNCLIPPED = 1e6
DENSE = {
    "finance_aml.square_student": "web/public/data/finance/square_student_weights.json",
    "telecom_nidd.square_network": "web/public/data/telecom_nidd/square_network.json",
    "medical_fl.encoder_square_head": "models/medical_breastmnist_encoder_square_head/weights.json",
}
CNN2D = {"medical_fl.square_student": "models/medical_breastmnist_square_student/weights.json"}
CNN3D = {"medical_fl.lidc_nodule3d_square_student": "models/medical_lidc_nodule3d_square_student/weights.json"}


# --- SEAL's primes and the headroom ---------------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for q in small:
        if n % q == 0:
            return n == q
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in small:  # deterministic below 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def seal_chain(N: int, bit_sizes: list[int]) -> list[int]:
    """SEAL CoeffModulus::Create: per size the largest primes 1 mod 2N below 2^bits, handed out from the back."""
    table: dict[int, list[int]] = {}
    for bits in set(bit_sizes):
        out, v = [], (1 << bits) - 2 * N + 1
        while len(out) < bit_sizes.count(bits):
            if is_prime(v):
                out.append(v)
            v -= 2 * N
        table[bits] = out
    return [table[b].pop() for b in bit_sizes]


def headroom(N: int, bit_sizes: list[int], scale_bits: int) -> dict:
    """The final scale of the three rescales, and (the data primes left) / (2 s3), exactly."""
    chain = seal_chain(N, bit_sizes)
    data = chain[:-1]                       # the last prime is the special prime for key switching
    if len(data) < 4:
        raise SystemExit(f"{bit_sizes}: a depth-three network needs at least four data primes")
    D = Fraction(2 ** scale_bits)
    s1 = D * D / data[-1]                   # a plaintext-weight product at 2^s, rescaled by the last data prime
    s2 = s1 * s1 / data[-2]                 # the square, rescaled
    s3 = s2 * D / data[-3]                  # the second plaintext-weight product, rescaled
    left = 1
    for q in data[:-3]:
        left *= q
    return {"chain": [str(q) for q in chain], "final_scale_over_2_to_s": float(s3 / D),
            "headroom": float(Fraction(left, 2) / s3)}


# --- The certificate ------------------------------------------------------------------------------------------------

def quadratic(A: np.ndarray, b: np.ndarray, w: np.ndarray, c0: float) -> tuple[np.ndarray, np.ndarray, float]:
    """sum_k w_k (A_k.z + b_k)^2 + c0 as z'Qz + 2p'z + s."""
    return (A.T * w) @ A, (A.T * w) @ b, float(c0 + (w * b ** 2).sum())


def safe_margin(Q: np.ndarray) -> float:
    return 1e-8 * max(1.0, float(np.abs(np.linalg.eigvalsh(Q)).max()))


def bound_from(Q: np.ndarray, p: np.ndarray, s: float, clip: float, mu: np.ndarray) -> float | None:
    """The bound at these multipliers, or None where D - Q is not safely positive definite."""
    M = np.diag(mu) - Q
    if np.any(mu < 0) or np.linalg.eigvalsh(M)[0] <= safe_margin(Q):
        return None
    return float(s + clip * clip * mu.sum() + p @ np.linalg.solve(M, p))


def certificate(Q: np.ndarray, p: np.ndarray, s: float, clip: float) -> tuple[float, np.ndarray]:
    n, c2 = Q.shape[0], clip * clip

    def F(mu: np.ndarray, t: float):
        M = np.diag(mu) - Q
        try:
            np.linalg.cholesky(M)
        except np.linalg.LinAlgError:
            return np.inf, None, None
        Minv = np.linalg.inv(M)
        v = Minv @ p
        val = c2 * mu.sum() + p @ v - t * np.linalg.slogdet(M)[1]
        g = c2 - v * v - t * np.diag(Minv)
        H = 2.0 * np.outer(v, v) * Minv + t * Minv * Minv
        return val, g, H

    mu = np.full(n, max(float(np.linalg.eigvalsh(Q)[-1]), 0.0) + 1.0)
    best = bound_from(Q, p, s, clip, mu)
    best_mu = mu.copy()
    t0 = max(1.0, abs(best - s)) / n
    t = t0
    while t > 1e-12 * t0:
        for _ in range(200):
            val, g, H = F(mu, t)
            step = -np.linalg.solve(H + 1e-12 * np.eye(n), g)
            dec = float(-g @ step)
            if not np.isfinite(dec) or dec < 1e-12 * max(1.0, abs(val)):
                break
            a = 1.0
            while a > 1e-14:
                cand = mu + a * step
                if np.all(cand >= 0) and F(cand, t)[0] <= val - 0.25 * a * dec:
                    break
                a *= 0.5
            if a <= 1e-14:
                break
            mu = cand
            b = bound_from(Q, p, s, clip, mu)
            if b is not None and b < best:
                best, best_mu = b, mu.copy()
        t *= 0.2
    return best, best_mu


def attained(Q: np.ndarray, p: np.ndarray, s: float, clip: float, rng: np.random.Generator,
             starts: int = 400) -> tuple[float, np.ndarray]:
    """The largest z'Qz + 2p'z + s a seeded coordinate ascent finds in the box, and the row that attains it."""
    n = Q.shape[0]
    best, best_z = -np.inf, None
    for _ in range(starts):
        z = rng.uniform(-clip, clip, n) if rng.random() < 0.5 else rng.choice([-clip, clip], n).astype(float)
        g = Q @ z + p
        for _ in range(200):
            moved = False
            for i in range(n):
                qi = Q[i, i]
                gi = g[i] - qi * z[i]
                if qi > 0:
                    new = clip if gi >= 0 else -clip
                elif qi < 0:
                    new = float(np.clip(-gi / qi, -clip, clip))
                else:
                    new = clip if gi > 0 else -clip
                if new != z[i]:
                    g += Q[:, i] * (new - z[i])
                    z[i] = new
                    moved = True
            if not moved:
                break
        v = float(z @ Q @ z + 2 * p @ z + s)
        if v > best:
            best, best_z = v, z.copy()
    return best, best_z


# --- The networks ---------------------------------------------------------------------------------------------------

def _sets(d: dict) -> dict:
    return {name: {"N": ps["N"], "coeff_mod_bits": ps["coeff_mod_bits"], "scale_bits": ps["scale_bits"],
                   **headroom(ps["N"], ps["coeff_mod_bits"], ps["scale_bits"])} for name, ps in d["ckks"].items()}


def _verdict(worst: float | None, sets: dict, why: str = "") -> dict:
    if worst is None:
        return {name: f"not certified: {why}" for name in sets}
    return {name: ("every input in the box fits" if worst < st["headroom"] else "not certified over the box")
            for name, st in sets.items()}


def dense(rel: str, rng: np.random.Generator) -> dict:
    raw = (ROOT / rel).read_bytes()
    d = json.loads(raw)
    W1 = np.array(d["w1"], float); b1 = np.array(d["b1"], float)
    W2 = np.array(d["w2"], float); b2 = np.array(d["b2"], float)
    clip = float(d["clip"])
    zero = np.all(W1 == 0, axis=1)
    sets = _sets(d)
    out = {"weights": rel, "weights_sha256": hashlib.sha256(raw).hexdigest(), "layout": "dense, one row a slot",
           "inputs": int(W1.shape[1]), "hidden_units": int(W1.shape[0]), "clip": clip, "sets": sets}
    if clip >= UNCLIPPED:
        out.update(classes=[], certified_largest_abs=None, verdict=_verdict(None, sets, "its inputs are not clipped"))
        return out
    classes, witnesses = [], []
    for c in range(W2.shape[0]):
        Q, p, s = quadratic(W1, b1, W2[c], b2[c])
        up, mu_up = certificate(Q, p, s, clip)
        neg, mu_dn = certificate(-Q, -p, -s, clip)
        a_max, z_max = attained(Q, p, s, clip, rng)
        a_min, z_min = attained(-Q, -p, -s, clip, rng)
        offset = float(b2[c] + (W2[c][zero] * b1[zero] ** 2).sum())
        classes.append({"class": c, "upper": up, "lower": -neg, "offset_added_after_the_last_rescale": offset,
                        "attained_max": a_max, "attained_min": -a_min,
                        "multipliers_upper": mu_up.tolist(), "multipliers_lower": mu_dn.tolist()})
        witnesses += [(abs(a_max), c, "max", z_max), (abs(a_min), c, "min", z_min)]
    worst = max(max(abs(r["upper"]), abs(r["lower"]), abs(r["upper"] - r["offset_added_after_the_last_rescale"]),
                    abs(r["lower"] - r["offset_added_after_the_last_rescale"])) for r in classes)
    top = max(witnesses, key=lambda t: t[0])
    out.update(classes=classes, certified_largest_abs=worst,
               attained_largest_abs=max(max(abs(r["attained_max"]), abs(r["attained_min"])) for r in classes),
               witness_row={"class": top[1], "side": top[2], "z": [round(float(v), 12) for v in top[3]]},
               verdict=_verdict(worst, sets))
    return out


def cnn2d_units(d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The 2D student as squared units: rows of A and b give each convolution output over the 196 pixels, V[k] the
    weight of its square in logit k (the dense weight averaged over its 2 x 2 pooling window); and the dense bias."""
    side = int(d["input"]["shape"][-1])
    n = side * side
    W = np.array(d["conv"]["weight"], float)[:, 0]
    bc = np.array(d["conv"]["bias"], float)
    Dw = np.array(d["dense"][0]["weight"], float)
    bd = np.array(d["dense"][0]["bias"], float)
    ch_n, pooled = W.shape[0], side // 2
    A, B, V = [], [], [[] for _ in range(Dw.shape[0])]
    for ch in range(ch_n):
        for i in range(side):
            for j in range(side):
                a = np.zeros(n)
                for di in range(3):
                    for dj in range(3):
                        r, cc = i + di - 1, j + dj - 1
                        if 0 <= r < side and 0 <= cc < side:
                            a[r * side + cc] += W[ch, di, dj]
                A.append(a)
                B.append(bc[ch])
                for k in range(Dw.shape[0]):
                    V[k].append(Dw[k, ch * pooled * pooled + (i // 2) * pooled + (j // 2)] / 4.0)
    return np.array(A), np.array(B), np.array(V), bd


def cnn2d(rel: str) -> dict:
    raw = (ROOT / rel).read_bytes()
    d = json.loads(raw)
    A, B, V, bd = cnn2d_units(d)
    n = A.shape[1]
    rad = np.abs(A).sum(axis=1)
    sq_max = np.maximum(np.abs(B - rad), np.abs(B + rad)) ** 2
    classes = []
    for k in range(V.shape[0]):
        Q, p, s = quadratic(A, B, V[k], bd[k])
        up, mu_up = certificate(Q, p, s, 1.0)
        neg, mu_dn = certificate(-Q, -p, -s, 1.0)
        classes.append({"class": k, "upper": up, "lower": -neg, "largest_slot_product": float((np.abs(V[k]) * sq_max).max()),
                        "multipliers_upper": mu_up.tolist(), "multipliers_lower": mu_dn.tolist()})
    worst = max(max(abs(r["upper"]), abs(r["lower"]), r["largest_slot_product"]) for r in classes)
    sets = _sets(d)
    return {"weights": rel, "weights_sha256": hashlib.sha256(raw).hexdigest(),
            "layout": "one image tiled over every slot; its logit fills every slot", "inputs": n,
            "input_range": [-1.0, 1.0], "classes": classes, "certified_largest_abs": worst, "sets": sets,
            "verdict": _verdict(worst, sets)}


def cnn3d_interval(d: dict) -> list[dict]:
    W = np.array(d["conv"]["weight"], float)[:, 0]
    bc = np.array(d["conv"]["bias"], float)
    Dw = np.array(d["dense"][0]["weight"], float)
    bd = np.array(d["dense"][0]["bias"], float)
    side, ch_n = 28, W.shape[0]
    pooled = side // 2
    inside = np.array([[1.0 if 0 <= i + t - 1 < side else 0.0 for i in range(side)] for t in range(3)])
    out = []
    for k in range(Dw.shape[0]):
        lo = hi = float(bd[k])
        abs_sum, largest = abs(float(bd[k])), 0.0
        for ch in range(ch_n):
            rad = np.einsum("abc,az,by,cx->zyx", np.abs(W[ch]), inside, inside, inside)
            sq_max = np.maximum(np.abs(bc[ch] - rad), np.abs(bc[ch] + rad)) ** 2
            sq_min = np.where((bc[ch] - rad <= 0) & (bc[ch] + rad >= 0), 0.0,
                              np.minimum((bc[ch] - rad) ** 2, (bc[ch] + rad) ** 2))
            v = Dw[k].reshape(ch_n, pooled, pooled, pooled)[ch].repeat(2, 0).repeat(2, 1).repeat(2, 2) / 8.0
            hi += float(np.where(v > 0, v * sq_max, v * sq_min).sum())
            lo += float(np.where(v > 0, v * sq_min, v * sq_max).sum())
            abs_sum += float((np.abs(v) * sq_max).sum())
            largest = max(largest, float((np.abs(v) * sq_max).max()))
        out.append({"class": k, "upper": hi, "lower": lo, "sum_of_absolute_terms": abs_sum,
                    "largest_voxel_product": largest})
    return out


def cnn3d(rel: str) -> dict:
    raw = (ROOT / rel).read_bytes()
    d = json.loads(raw)
    classes = cnn3d_interval(d)
    worst = max(r["sum_of_absolute_terms"] for r in classes)
    sets = _sets(d)
    return {"weights": rel, "weights_sha256": hashlib.sha256(raw).hexdigest(),
            "layout": "one crop in blocks; a rotate-and-add puts its logit in every slot", "inputs": 28 ** 3,
            "input_range": [-1.0, 1.0], "method": "interval arithmetic; the bound is the sum of every term's absolute value",
            "classes": classes, "certified_largest_abs": worst, "sets": sets, "verdict": _verdict(worst, sets)}


def encoder_head_on_page_images() -> float | None:
    """The R1b head's largest |logit| on the 156 test images, where the published encoder graph is at hand."""
    graphs = os.environ.get("QSH_PUBLISHED_GRAPHS")
    key = "models/medical_breastmnist_encoder_square_head"
    onnx = Path(graphs, key, "onnx", "encoder.onnx") if graphs else None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if onnx is None or not onnx.exists():
        return None
    w = json.loads((ROOT / key / "weights.json").read_text())
    e = json.loads((ROOT / key / "eval_sample.json").read_text())
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    x = np.array(e["samples"], np.float32).reshape(-1, 1, 28, 28)
    lat = sess.run(["latent"], {sess.get_inputs()[0].name: x})[0].astype(float)
    scale = np.array(w["scale"], float)
    z = np.clip((lat - np.array(w["centre"], float)) / np.where(scale == 0, 1, scale), -w["clip"], w["clip"])
    h = z @ np.array(w["w1"], float).T + np.array(w["b1"], float)
    return float(np.abs((h * h) @ np.array(w["w2"], float).T + np.array(w["b2"], float)).max())


def run() -> dict:
    rng = np.random.default_rng(SEED)
    nets: dict[str, dict] = {}
    for key, rel in DENSE.items():
        nets[key] = dense(rel, rng)
    for key, rel in CNN2D.items():
        nets[key] = cnn2d(rel)
    for key, rel in CNN3D.items():
        nets[key] = cnn3d(rel)
    page = encoder_head_on_page_images()
    if page is not None:
        nets["medical_fl.encoder_square_head"]["page_images_largest_abs_logit"] = page
    return {"_generated_by": "scripts/certify_square_logit_bound.py; do not edit by hand", "seed": SEED, "networks": nets}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help=f"write {RECORD.relative_to(ROOT)}")
    args = ap.parse_args()
    rec = run()
    for key, net in rec["networks"].items():
        worst = net["certified_largest_abs"]
        sets = ", ".join(f"{n}: headroom {s['headroom']:.2f}, {net['verdict'][n]}" for n, s in net["sets"].items())
        print(f"{key}: certified |value| <= {worst if worst is None else round(worst, 1)}; {sets}")
    if args.write:
        RECORD.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"wrote {RECORD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
