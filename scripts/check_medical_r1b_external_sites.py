#!/usr/bin/env python3
"""R1b on two unseen sites, as pre-registered (Round 86, batch 21).

`references/medical-r1b-external-sites-preregistration.md` was committed (0605f54) before any model below scored any
image named there; this script refuses to run unless that file hashes to the SHA-256 held here, and unless every model
file is the one it names.

    QSH_DATA_ROOT=<data-full> QSH_PUBLISHED_GRAPHS=<checkout> python scripts/check_medical_r1b_external_sites.py \
        --second-work DIR [--stage data|score|ckks|all]

`--second-work` is the second encoder-head run's work directory (`r1_e1_seed*.onnx`, `r1b_head_seed*.json`,
`control_seed2/`). Stages, in order:

- data: both sites' images, labels and patients; the 28 x 28 inputs, whole and cropped; the leakage check against the
  breast pool's cache. No model runs.
- score: R1b's five seeds, the control, the page's square student and the teacher on both sites and both arms; the
  figures with patient-resampled intervals; the paired DeLong tests of R1b against the control; criterion E1.
- ckks: R1b's head on each site's whole-image latents under A2 and B through the page's own module, 30 runs a set and
  site; criterion E2.

Writes `docs/measurements/medical-r1b-external-sites-2026-11-30.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PREREG = REPO / "references" / "medical-r1b-external-sites-preregistration.md"
PREREG_SHA256 = "081d41734fb9c38debccfb83bea1783c3cae8ce6826426db14f4ece8fe0b1567"
RECORD = REPO / "docs" / "measurements" / "medical-r1b-external-sites-2026-11-30.json"
SECOND = REPO / "docs" / "measurements" / "medical-encoder-head-second-2026-11-30.json"

BUSBRA_SHA256 = "ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff"
POOL_SHA256 = "a5cf51f6f4f91fb11c2c3165d6bb7980567f21fe36535ed2394550798a8d15c6"
ENCODER_SHA256 = {1: "5b1c2ac33785f19dc34817cd40ccaa43bd72cd7e4fba41554f677a8e968863c5",
                  2: "31964cf7c8e96f1d293ea143a1d2154374e2bd8d4462a22a9ed4d94f8fb5103b",
                  3: "06082df36d508c3c25f1d62a7c68a6bebc818bd0ad99d8d8a8e674130637f95d",
                  4: "6be882eded9df095fcfa72907d487b08e87acb7e32f46cae5263a217d32483bf",
                  5: "0e3268188be2614f4bc70245b3cf1d2e48f0186c3860f21d0b893a7732cdb16a"}
HEAD_SHA256 = {1: "c0b7c76701b3b6c5879e632b30fd61091855c83c976efa938f6952d87417d49c",
               2: "1900fdff54ff3a6e21656ca18a8fe3e4d137428b744efc91214f5bfb22b2b837",
               3: "bf04c644a0914c2b6f0841bc692d2517c56039a806fe4bf9d1a753069218851b",
               4: "c5e6afa8d0123bf8ecec0eae19b60900f048d0259c868df4e6566a46608a537c",
               5: "fb3a81223e0ece85d0ad46f86dbe798681b49c3713c0fa45fee3787c774c1f7e"}
CONTROL_SHA256 = "4cd73facb473182a052e0f5c9ab4e7d4bbdf0bf1212501434911fa28f875af82"
SEEDS, EXPORTED = (1, 2, 3, 4, 5), 2
MARGIN, NEARDUP_R, ALPHA = 0.12, 0.98, 0.05
SITES = ("busbra_odd", "breast")
ARMS = ("whole", "crop")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


S2 = _load("check_breast_framing_normalisation_second_site", REPO / "scripts" / "check_breast_framing_normalisation_second_site.py")
B = S2.B                    # check_busbra_external: sha256, normalise, figures, MODELS, pins, graph_path; src/ on the path
E2 = _load("check_medical_encoder_head_second", REPO / "scripts" / "check_medical_encoder_head_second.py")


def check_preregistration() -> None:
    got = B.sha256(PREREG)
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")


def data_root() -> Path:
    from qsh.models import datasets as D

    return Path(D.data_root())


def sites() -> dict:
    """BUS-BRA's patients at odd 0-based positions of the sorted case numbers, and all of BrEaST-Lesions-USG."""
    root = data_root()
    zpath = root / "raw" / "bus-bra" / "BUSBRA.zip"
    if B.sha256(zpath) != BUSBRA_SHA256:
        raise SystemExit("BUSBRA.zip is not the archive the pre-registration names: run nothing")
    bb = S2.load_busbra(zpath)
    cases = sorted({int(p) for p in bb["patient"]})
    held = set(cases[1::2])                       # the pool took cases[0::2] (scripts/build_breast_ultrasound_pool.py)
    keep = [i for i, p in enumerate(bb["patient"]) if int(p) in held]
    busbra = {"name": "BUS-BRA, patients at odd positions", "gray": [bb["gray"][i] for i in keep],
              "box": [bb["box"][i] for i in keep], "label": bb["label"][keep], "patient": [bb["patient"][i] for i in keep],
              "patients": len(held), "pool_patients_not_scored": len(cases) - len(held), "archive_sha256": BUSBRA_SHA256}
    breast = S2.load_breast(root / "raw" / "breast-lesions-usg")
    return {"busbra_odd": busbra, "breast": breast}


def inputs(ds: dict) -> dict[str, np.ndarray]:
    whole = np.stack([S2._to28(g) for g in ds["gray"]])
    crop = np.stack([S2._to28(S2._crop(g, b, MARGIN)) for g, b in zip(ds["gray"], ds["box"], strict=True)])
    return {"whole": whole, "crop": crop}


def leakage(images: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Each image's largest Pearson r at 28 x 28 against any pool image (a constant image scores 0)."""
    def unit(x: np.ndarray) -> np.ndarray:
        x = x.reshape(len(x), -1).astype(np.float64)
        x = x - x.mean(1, keepdims=True)
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return np.divide(x, n, out=np.zeros_like(x), where=n > 0)
    return (unit(images) @ unit(pool).T).max(1)


def square_logits(w: dict, z: np.ndarray) -> np.ndarray:
    """The page's square head in the clear: standardise, clip, dense, square, dense (as square_scores, with both logits)."""
    zs = np.clip((z - np.array(w["centre"])) / np.array(w["scale"]), -w["clip"], w["clip"])
    h = zs @ np.array(w["w1"]).T + np.array(w["b1"])
    return (h * h) @ np.array(w["w2"]).T + np.array(w["b2"])


def r1b_files(second: Path) -> dict[int, tuple[Path, dict]]:
    """Each seed's encoder graph and head, every one at the SHA-256 the pre-registration names; seed 2 is the published pair."""
    # B.pins() reads only its own models from the shipped config; this model's pins are in models/hub_file_hashes.json.
    pinned = json.loads((REPO / "models" / "hub_file_hashes.json").read_text())["medical_fl.encoder_square_head"]["files"]
    folder = REPO / "models" / "medical_breastmnist_encoder_square_head"
    pub_enc, pub_w = folder / "onnx" / "encoder.onnx", folder / "weights.json"
    if B.sha256(pub_enc) != pinned["onnx/encoder.onnx"] or B.sha256(pub_w) != pinned["weights.json"]:
        raise SystemExit("the published encoder or head is not the pinned file: run nothing")
    out = {}
    for s in SEEDS:
        enc, head = second / f"r1_e1_seed{s}.onnx", second / f"r1b_head_seed{s}.json"
        if B.sha256(enc) != ENCODER_SHA256[s] or B.sha256(head) != HEAD_SHA256[s]:
            raise SystemExit(f"R1b seed {s}: the work directory's encoder or head is not the one named: run nothing")
        out[s] = (enc, json.loads(head.read_text()))
    if B.sha256(pub_enc) != ENCODER_SHA256[EXPORTED]:
        raise SystemExit("the published encoder is not seed 2's: run nothing")
    out[EXPORTED] = (pub_enc, json.loads(pub_w.read_text()))
    return out


def encode(path: Path, u8: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = B.normalise(u8)
    return np.concatenate([s.run(None, {"input": x[i:i + 256]})[0] for i in range(0, len(x), 256)]).astype(np.float64)


def control_model(second: Path):
    import torch
    from safetensors.torch import load_file

    p = second / "control_seed2" / "model.safetensors"
    if B.sha256(p) != CONTROL_SHA256:
        raise SystemExit("control_seed2 is not the checkpoint the pre-registration names: run nothing")
    m = E2.SQ.square_student()
    m.load_state_dict(load_file(str(p)))
    m.cpu().eval()
    torch.set_grad_enabled(False)
    return m


def control_logits(model, u8: np.ndarray) -> np.ndarray:
    """As the second run scored it: the normalised 28 x 28 input, area-downsampled to 14 x 14, on the CPU."""
    import torch

    from qsh.ai.cnn_layers import downsample

    x14 = np.asarray(downsample(B.normalise(u8), 14), dtype=np.float32)
    return model(torch.tensor(x14)).numpy().astype(np.float64)


def published_sessions() -> dict:
    import onnxruntime as ort

    pinned = B.pins()
    out = {}
    for name in ("medical_fl.square_student", "medical_fl.resnet18 (fp32)"):
        key, directory, graph, side = B.MODELS[name]
        p = B.graph_path(directory, graph)
        if B.sha256(p) != pinned.get(key, {}).get(f"onnx/{graph}"):
            raise SystemExit(f"{name}: {graph} is not the pinned file: run nothing")
        out[name] = (ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]), side)
    return out


def guard_on_breastmnist(files: dict, control) -> dict:
    """Seed 2 and the control must give back the second record's BreastMNIST test AUCs before anything new is scored."""
    from sklearn.metrics import roc_auc_score

    rec = json.loads(SECOND.read_text())
    d = E2.breastmnist()
    u8 = np.clip(np.rint((d["test"]["x28"][:, 0] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    y = d["test"]["y"]
    enc, w = files[EXPORTED]
    lg = square_logits(w, encode(enc, u8))
    r1b = float(roc_auc_score(y, lg[:, 1] - lg[:, 0]))
    want_r1b = rec["arms"]["R1b"]["seeds"][str(EXPORTED)]["test_auc_all_156"]
    lc = control_logits(control, u8)
    ctl = float(roc_auc_score(y, lc[:, 1] - lc[:, 0]))
    want_ctl = rec["control"]["exported_test_auc_all_156"]
    if abs(r1b - want_r1b) > 2e-3 or abs(ctl - want_ctl) > 1e-6:
        raise SystemExit(f"the guard on BreastMNIST failed: R1b {r1b:.6f} vs {want_r1b:.6f}, control {ctl:.6f} vs {want_ctl:.6f}")
    return {"r1b_seed2_test_auc_all_156": r1b, "recorded": want_r1b, "control_test_auc_all_156": ctl, "recorded_control": want_ctl}


def _one_sided(y_mal: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    from qsh.models import metrics

    return metrics.delong_paired(y_mal, a, b)


def stage_score(work: Path, second: Path) -> dict:
    from qsh.models import metrics

    check_preregistration()
    data = json.loads((work / "data.json").read_text())
    arrays = np.load(work / "inputs.npz")
    files = r1b_files(second)
    control = control_model(second)
    guard = guard_on_breastmnist(files, control)
    pub = published_sessions()
    out = {"guard_on_breastmnist": guard, "sites": {}}
    pvals = {}
    for site in SITES:
        label = arrays[f"{site}_label"]
        patient = data[site]["patient"]
        flagged = np.array(data[site]["leakage_flagged_indices"], dtype=int)
        keep = np.setdiff1d(np.arange(len(label)), flagged)
        site_out = {}
        for arm in ARMS:
            u8 = arrays[f"{site}_{arm}"]
            logits = {f"R1b seed {s}": square_logits(w, encode(enc, u8)) for s, (enc, w) in files.items()}
            logits["control (seed 2)"] = control_logits(control, u8)
            x = B.normalise(u8)
            logits.update(S2.scores(pub, x))
            figs = {k: B.figures(v, label, patient) for k, v in logits.items()}
            seeds = [figs[f"R1b seed {s}"]["auc"] for s in SEEDS]
            y_mal = (label == B.MALIGNANT).astype(int)
            score = lambda lg: lg[:, B.MALIGNANT] - lg[:, 1 - B.MALIGNANT]  # noqa: E731
            dl = _one_sided(y_mal, score(logits[f"R1b seed {EXPORTED}"]), score(logits["control (seed 2)"]))
            arm_out = {"images": int(len(label)), "malignant": int(y_mal.sum()), "figures": figs,
                       "r1b_five_seeds_auc": {"mean": float(np.mean(seeds)), "min": float(np.min(seeds)), "max": float(np.max(seeds))},
                       "paired_delong_r1b_vs_control": dl}
            if len(flagged):
                arm_out["without_the_leakage_flagged"] = {
                    k: B.figures(logits[k][keep], label[keep], [patient[i] for i in keep])
                    for k in (f"R1b seed {EXPORTED}", "control (seed 2)")}
            site_out[arm] = arm_out
            print(site, arm, {k: round(v["auc"], 4) for k, v in figs.items()}, "p", round(dl["p_one_sided"], 4), flush=True)
            if arm == "whole":
                pvals[site] = dl["p_one_sided"]
        out["sites"][site] = site_out
    holm = metrics.holm(pvals, ALPHA)
    out["criteria"] = {"E1": {site: {"p_one_sided": pvals[site], "rejected_by_holm": bool(holm["rejected"][site]),
                                     "r1b_carries_better_than_the_control": bool(holm["rejected"][site])} for site in SITES},
                       "E1_alpha": ALPHA}
    return out


def stage_data(work: Path) -> dict:
    check_preregistration()
    pool_path = data_root() / "artifacts" / "breast_us_pool" / "pool_breast_28.npz"
    if B.sha256(pool_path) != POOL_SHA256:
        raise SystemExit("pool_breast_28.npz is not the cache the pre-registration names: run nothing")
    pool = np.load(pool_path)["images"]
    ds = sites()
    arrays, data = {}, {}
    for site in SITES:
        x = inputs(ds[site])
        r = leakage(x["whole"], pool)
        flagged = np.flatnonzero(r >= NEARDUP_R)
        arrays[f"{site}_whole"], arrays[f"{site}_crop"] = x["whole"], x["crop"]
        arrays[f"{site}_label"] = np.asarray(ds[site]["label"])
        data[site] = {"name": ds[site]["name"], "images": int(len(x["whole"])),
                      "malignant": int((np.asarray(ds[site]["label"]) == B.MALIGNANT).sum()),
                      "patients": len(set(ds[site]["patient"])), "patient": list(ds[site]["patient"]),
                      "images_without_a_box_scored_whole": int(sum(b is None for b in ds[site]["box"])),
                      "leakage_largest_r": float(r.max()), "leakage_flagged_indices": flagged.tolist(),
                      "leakage_flagged": int(len(flagged))}
        print(site, {k: v for k, v in data[site].items() if k not in ("patient", "leakage_flagged_indices")}, flush=True)
    data["busbra_odd"]["pool_patients_not_scored"] = ds["busbra_odd"]["pool_patients_not_scored"]
    np.savez(work / "inputs.npz", **arrays)
    (work / "data.json").write_text(json.dumps(data))
    return data


def stage_ckks(work: Path, second: Path) -> dict:
    check_preregistration()
    arrays = np.load(work / "inputs.npz")
    enc, w = r1b_files(second)[EXPORTED]
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for site in SITES:
            raw = encode(enc, arrays[f"{site}_whole"])
            file = Path(tmp, f"{site}.json")
            file.write_text(json.dumps({"weights": w, "raw": raw.tolist()}))
            sets = {}
            for name in E2.SETS:
                harness, bundle = Path(tmp, f"h_{site}_{name}.mjs"), Path(tmp, f"b_{site}_{name}.mjs")
                harness.write_text(E2.SQUARE_HARNESS)
                res = subprocess.run(["node", str(harness), str(E2.WEB), str(bundle), str(file), name, str(E2.RUNS)],
                                     cwd=E2.WEB, capture_output=True, text=True, timeout=14400)
                if res.returncode:
                    raise SystemExit(f"{site}: the CKKS harness failed under {name}: {res.stderr[-600:]}")
                runs = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
                if len(runs) != E2.RUNS or any(r["rows"] != len(raw) for r in runs):
                    raise SystemExit(f"{site} {name}: {len(runs)} runs, not {E2.RUNS} of {len(raw)} rows")
                errs = [r["maxAbsError"] for r in runs]
                sets[name] = {"runs": E2.RUNS, "rows": len(raw), "largest_logit_error": max(errs),
                              "median_logit_error": float(np.median(errs)), "runs_over_limit": sum(e > E2.LIMIT for e in errs),
                              "decisions_changed_beyond_twice_the_error": sum(r["widerMarginChanged"] for r in runs),
                              "decisions_differ_any_margin": sum(r["decisionsDiffer"] for r in runs)}
                print(site, name, sets[name], flush=True)
            out[site] = sets
    e2 = all(s["runs_over_limit"] == 0 and s["decisions_changed_beyond_twice_the_error"] == 0
             for site in out.values() for s in site.values())
    return {"sets": out, "E2_holds": bool(e2), "limit": E2.LIMIT}


def stage_compare(work: Path, second: Path) -> dict:
    """Descriptive, added after the record: why the control's figures equal the page's square student's.

    The control is that student's recipe refitted (the second run); here its logits (PyTorch) are set against the published
    ONNX graph's on every input scored above. It decides nothing.
    """
    check_preregistration()
    arrays = np.load(work / "inputs.npz")
    control = control_model(second)
    pub = published_sessions()
    out = {}
    for site in SITES:
        for arm in ARMS:
            u8 = arrays[f"{site}_{arm}"]
            lc = control_logits(control, u8)
            lp = S2.scores(pub, B.normalise(u8))["medical_fl.square_student"]
            out[f"{site}_{arm}"] = {"rows": int(len(u8)), "largest_logit_difference": float(np.max(np.abs(lc - lp))),
                                    "argmax_differs": int((lc.argmax(1) != lp.argmax(1)).sum())}
            print(site, arm, out[f"{site}_{arm}"], flush=True)
    return {"control_vs_page_square_student": out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--second-work", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="this run's work directory, outside the repository")
    ap.add_argument("--stage", choices=("data", "score", "ckks", "compare", "all"), default="all")
    a = ap.parse_args()
    check_preregistration()
    if REPO in a.work.resolve().parents or a.work.resolve() == REPO:
        raise SystemExit("--work must be outside the repository")
    a.work.mkdir(parents=True, exist_ok=True)
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {
        "preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256, "committed_in": "0605f54"}}
    if a.stage in ("data", "all"):
        d = stage_data(a.work)
        rec["data"] = {s: {k: v for k, v in d[s].items() if k != "patient"} for s in SITES}
    if a.stage in ("score", "all"):
        rec["score"] = stage_score(a.work, a.second_work)
    if a.stage in ("ckks", "all"):
        rec["ckks"] = stage_ckks(a.work, a.second_work)
    if a.stage == "compare":
        rec["descriptive_after_the_record"] = stage_compare(a.work, a.second_work)
    import onnxruntime
    import sklearn
    import torch

    rec["environment"] = {"python": platform.python_version(), "numpy": np.__version__, "onnxruntime": onnxruntime.__version__,
                          "torch": torch.__version__, "scikit-learn": sklearn.__version__, "machine": platform.machine()}
    RECORD.write_text(json.dumps(rec, indent=1, sort_keys=False) + "\n")
    print("record:", RECORD.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
