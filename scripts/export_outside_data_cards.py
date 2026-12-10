#!/usr/bin/env python3
"""The page files for three checks against outside data (Round 86, batch 13; the owner's choice of 2026-11-28 to show
them): the BreastMNIST models on BUS-BRA (medical page), SatQuMA's key lengths recomputed (satellite page), and a PFCP
attack detector on attack days it never saw (telecom page); from batch 16 (the owner's choice of 2026-11-29), three
more 5G-core PFCP datasets audited (telecom page); and, from batch 42 (the owner's choice of 2026-12-10), batch 41's
three checks on honest data (telecom page) and the three QSDC models kept off the downlink figure (satellite page).

Each file is built from its committed record only, keeps aggregate figures, and carries its dataset's credit; no image,
flow, row or per-patient figure is shipped. `--check` compares each page file with what this would write.

    python scripts/export_outside_data_cards.py [--check]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MEAS = REPO / "docs" / "measurements"
CC_BY = "https://creativecommons.org/licenses/by/4.0/"

BUSBRA = MEAS / "medical-busbra-external-2026-11-28.json"
BREAST = MEAS / "medical-breast-framing-normalisation-second-site-2026-11-28.json"
BUSI_CROPS = MEAS / "medical-busi-crop-students-2026-11-29.json"
SATQKD = MEAS / "satellite-satqkd-key-length-2026-11-28.json"
SATQKD_B_PRIME = MEAS / "satellite-satqkd-key-length-b-prime-2026-11-28.json"
SATQKD_B_DOUBLE_PRIME = MEAS / "satellite-satqkd-key-length-b-double-prime-2026-11-28.json"
PFCP = MEAS / "telecom-pfcp-held-out-day-2026-11-29.json"
PFCP_AUDIT = MEAS / "telecom-pfcp-audit-app-layer-normal-only-2026-11-29.json"
ATTACKS5G = MEAS / "telecom-5g-attacks-pfcp-2026-11-29.json"
SAGE5GC = MEAS / "telecom-sage5gc-own-code-2026-11-29.json"
CTD5G_HEADER = MEAS / "telecom-ctd5g-pfcp-structure-header-2026-11-29.json"
CTD5G_STRUCTURE = MEAS / "telecom-ctd5g-pfcp-structure-2026-11-29.json"
HONEST_FALSE_ALARMS = MEAS / "irelandqci-honest-false-alarms.json"
HONEST_QBER_SHIFT = MEAS / "telecom-qkd-detector-qber-shift.json"
HONEST_PQ_TLS = MEAS / "nidd-pq-tls-flows.json"
QSDC_A = MEAS / "satellite-qsdc-zaunders.json"
QSDC_B = MEAS / "satellite-qsdc-zhang2022.json"
QSDC_C = MEAS / "satellite-qsdc-qmf-frames.json"

OUT = {
    "busbra": REPO / "web" / "public" / "data" / "medical" / "busbra_external.json",
    "satqkd": REPO / "web" / "public" / "data" / "satellite" / "satqkd_check.json",
    "pfcp": REPO / "web" / "public" / "data" / "telecom" / "pfcp_held_out_day.json",
    "pfcp_datasets": REPO / "web" / "public" / "data" / "telecom" / "pfcp_datasets_audit.json",
    "honest": REPO / "web" / "public" / "data" / "telecom" / "honest_data_checks.json",
    "qsdc_models": REPO / "web" / "public" / "data" / "satellite" / "qsdc_models.json",
}

LABELS = {
    "medical_fl.resnet18 (int8)": "ResNet-18, its int8 graph (the page's build)",
    "medical_fl.resnet18 (fp32)": "ResNet-18, its fp32 graph",
    "medical_fl.resnet50": "ResNet-50",
    "medical_fl.student": "CKKS student (14 x 14)",
    "medical_fl.square_student": "Square student, fully encrypted (14 x 14)",
}
#: Each PFCP run by its folder's name: the attack and its date (the deletion run's folder writes its date day first).
RUNS = {
    "20221005_PFCP_Sess_Establishment_DoS_Test_05_4h": ("session establishment", "2022-10-05"),
    "20221310_PFCP_PFCP_Sess_Deletion_DoS_Test_07_4h": ("session deletion", "2022-10-13"),
    "20221101_PFCP_PFCP_Sess_Modification_DoS_DROP_Test_07_4h": ("session modification, DROP flag", "2022-11-01"),
    "20221122_PFCP_PFCP_Sess_Modification_DoS_DUPL_Test_08_4h": ("session modification, DUPL flag", "2022-11-22"),
}


def r6(v: float | None) -> float | None:
    return None if v is None else round(float(v), 6)


def busbra() -> dict:
    r = json.loads(BUSBRA.read_text())
    # The second site (Round 86, batch 14; the owner's choice of 2026-11-29 to show it): BrEaST-Lesions-USG, whole images.
    br = json.loads(BREAST.read_text())["datasets"]["breast"]
    models = []
    for key, m in r["models"].items():
        b, t = m["busbra"], m["breastmnist_test_same_graph"]
        w = br["whole"][key]
        models.append({"key": key, "label": LABELS[key], "breastmnist_auc": r6(t["auc"]), "busbra_auc": r6(b["auc"]),
                       "breast_auc": r6(w["auc"]), "breast_auc_ci95": [r6(x) for x in w["auc_ci95"]],
                       "busbra_auc_ci95": [r6(x) for x in b["auc_ci95"]], "busbra_auprc": r6(b["auprc"]),
                       "busbra_accuracy": r6(b["accuracy"]),
                       "malignant_detected": b["confusion_rows_true_cols_predicted_malignant_benign"][0][0],
                       "per_device_auc": {d: r6(v["auc"]) for d, v in m["per_device"].items() if not v.get("counts_only")}})
    ckks = {"student": r["models"]["medical_fl.student"]["ckks"]["page_context"],
            "square_student": r["models"]["medical_fl.square_student"]["ckks"]}
    bs = br["arm_s"]["ckks"]
    second = {"name": "BrEaST-Lesions-USG", "images": br["images"], "patients": br["patients"], "malignant": br["malignant"],
              "preregistration": json.loads(BREAST.read_text())["preregistration"]["file"], "record": str(BREAST.relative_to(REPO)),
              "ckks_largest_logit_error": max([bs["medical_fl.student"]["page_context"]["largest_abs_logit_difference"]]
                                              + [v["largest_abs_logit_difference"] for v in bs["medical_fl.square_student"].values()]),
              "ckks_decisions_changed": bs["medical_fl.student"]["page_context"]["decisions_changed"]
                                        + sum(v["decisions_changed"] for v in bs["medical_fl.square_student"].values()),
              "attribution": ("A. Pawlowska et al., 'A Curated Benchmark Dataset for Ultrasound Based Breast Lesion Analysis "
                              "(Breast-Lesions-USG)' (Version 1) [dataset], The Cancer Imaging Archive (2024), doi:10.7937/9WKK-Q141, "
                              "CC BY 4.0; descriptor Scientific Data 11:148 (2024), doi:10.1038/s41597-024-02984-z")}
    bc = json.loads(BUSI_CROPS.read_text())
    crops = {"preregistration": bc["preregistration"]["file"], "record": str(BUSI_CROPS.relative_to(REPO)),
             "students": {k: {"busbra_crops_auc_mean": r6(v["over_seeds"]["busbra"]["mean"]),
                              "breast_crops_auc_mean": r6(v["over_seeds"]["breast"]["mean"]),
                              "breastmnist_whole_frames_auc_mean": r6(v["over_seeds"]["breastmnist_test"]["mean"]),
                              "published_busbra_crops_auc": r6(v["published_on_the_same_crops"]["busbra"]["auc"]),
                              "published_breast_crops_auc": r6(v["published_on_the_same_crops"]["breast"]["auc"]),
                              "criteria_held": all(v["criteria"].values())}
                          for k, v in bc["students"].items()}}
    return {"_generated_by": "scripts/export_outside_data_cards.py; do not edit by hand",
            "preregistration": r["preregistration"]["file"], "record": str(BUSBRA.relative_to(REPO)),
            "images": r["images"], "patients": r["patients"], "malignant": r["malignant"], "devices": r["devices"],
            "models": models, "second_site": second, "crop_retraining": crops,
            "ckks": {"student_largest_logit_error": ckks["student"]["largest_abs_logit_difference"],
                     "student_decisions_changed": ckks["student"]["decisions_changed"],
                     "square_student": {s: {"largest_logit_error": v["largest_abs_logit_difference"],
                                            "decisions_changed": v["decisions_changed"]} for s, v in ckks["square_student"].items()}},
            "licence": "CC-BY-4.0", "licence_url": CC_BY,
            "attribution": ("W. Gomez-Flores, M. J. Gregorio-Calas and W. C. de Albuquerque Pereira, 'BUS-BRA: A breast "
                            "ultrasound dataset for assessing computer-aided diagnosis systems', Medical Physics 51(4):3110-3123 "
                            "(2024), doi:10.1002/mp.16812; dataset Zenodo 8231412, CC BY 4.0 on the record, whose LICENSE.txt "
                            "asks that work using it cite that article"),
            "modifications": "figures computed from BUS-BRA and BrEaST-Lesions-USG by the pre-registered checks; no image or "
                             "per-patient figure is shipped"}


def satqkd() -> dict:
    a, b = json.loads(SATQKD.read_text()), json.loads(SATQKD_B_PRIME.read_text())
    c = json.loads(SATQKD_B_DOUBLE_PRIME.read_text())
    if not c["check_b_prime_reproduced"]:
        raise SystemExit(f"{SATQKD_B_DOUBLE_PRIME.name} did not reproduce Check B': export nothing")
    files = {k: v for k, v in a["check_a"].items() if k != "meets"}
    variants = {(x["file"], x["dt_s"]): x["variants"] for x in c["check_b_double_prime"]["rows"]}
    rows = []
    for x in b["check_b_prime"]["rows"]:
        s, o = x["satquma"], x["this_project"]
        v = variants[(x["file"], x["dt_s"])]
        rows.append({"file": x["file"], "half_window_s": x["dt_s"], "satquma_key": s["key"], "this_project_key": round(o["key"]),
                     "key_ratio": r6(x["key_ratio"]), "key_basis_count_ratio": r6(x["key_basis_count_ratio"]),
                     "satquma_phase_error": r6(s["phase_error"]), "this_project_phase_error": r6(o["phase_error"]),
                     # Check B'' (the second addendum): SatQuMA's differences added one at a time, each a ratio to its key.
                     "with_cap_key_ratio": r6(v["a"]["key_ratio"]),
                     "with_cap_and_satellite_statistics_key_ratio": r6(v["b"]["key_ratio"]),
                     "with_cap_statistics_and_slots_key_ratio": r6(v["c"]["key_ratio"]),
                     "with_cap_statistics_and_slots_key_basis_count_ratio": r6(v["c"]["key_basis_count_ratio"]),
                     "with_cap_statistics_and_slots_phase_error": r6(v["c"]["phase_error"])})
    return {"_generated_by": "scripts/export_outside_data_cards.py; do not edit by hand",
            "preregistration": a["preregistration"]["file"], "addenda": [b["addendum"]["file"], c["addendum"]["file"]],
            "records": [str(SATQKD.relative_to(REPO)), str(SATQKD_B_PRIME.relative_to(REPO)),
                        str(SATQKD_B_DOUBLE_PRIME.relative_to(REPO))],
            "satellite_statistics": c["check_b_double_prime"]["statistics"]["satellite_page"],
            "check_a": {"rows": sum(v["rows"] for v in files.values()),
                        "rows_with_a_key": sum(v["rows_with_a_key"] for v in files.values()),
                        "keyed_equal": sum(v["keyed_equal"] for v in files.values()),
                        "rows_without_a_key": sum(v["rows_without_a_key"] for v in files.values()),
                        "meets": a["check_a"]["meets"]},
            "check_b_found_a_key": any(r.get("computed") and (r.get("this_project") or {}).get("key", float("-inf")) > 0
                                       for r in a["check_b"]["rows"]),
            "check_b_prime": rows,
            "licence": "CC-BY-4.0", "licence_url": CC_BY,
            "attribution": ("J. S. Sidhu, 'SatQKD_sim_data', Zenodo 8101679 (2023), CC BY 4.0: the data behind J. S. Sidhu et "
                            "al., 'Finite key performance of satellite quantum key distribution under practical constraints', "
                            "arXiv:2301.13209"),
            "modifications": "figures recomputed from the deposit's terms by the pre-registered check and its two addenda; no row is shipped"}


def pfcp() -> dict:
    r = json.loads(PFCP.read_text())
    audit = json.loads(PFCP_AUDIT.read_text())["arm_a_audit"]
    days = []
    for run, (attack, day) in RUNS.items():
        v = r["held_out_days"][run]
        # The audit (pre-registered, run after this check): does each label follow the address pairs, and how often
        # do each label's application-layer flows carry the day's attack message?
        a = audit[run]
        share = a["app"]["attack_counter"]["share_non_zero_per_label"]
        labels = {"follow_address_pairs": a["cic"]["share_whose_label_is_their_address_pairs_majority"] == 1.0,
                  "attack_message_in_malicious": r6(share.get("Malicious")), "attack_message_in_normal": r6(share.get("Normal")),
                  "attack_message": a["app"]["attack_counter"]["column"]}
        labels["consistent_with_the_attack"] = bool(labels["attack_message_in_malicious"] > labels["attack_message_in_normal"])
        if not v.get("scorable"):
            days.append({"attack": attack, "date": day, "scorable": False, "labels": labels})
            continue
        s, t = v["student"], v["teacher"]
        days.append({"attack": attack, "date": day, "scorable": True, "labels": labels, "flows": v["held_out_rows"],
                     "malicious": v["held_out_malicious"],
                     "teacher_auc": {k: r6(t["auc"][k]) for k in ("mean", "min", "max")},
                     "teacher_detection_rate": r6(t["detection_rate"]["mean"]),
                     "teacher_false_positive_rate": r6(t["false_positive_rate"]["mean"]),
                     "student_auc": r6(s["auc"]), "student_auc_ci95": [r6(x) for x in s["auc_ci95"]],
                     "student_detection_rate": r6(s["detection_rate"]), "student_false_positive_rate": r6(s["false_positive_rate"])})
    return {"_generated_by": "scripts/export_outside_data_cards.py; do not edit by hand",
            "preregistration": r["preregistration"]["file"], "record": str(PFCP.relative_to(REPO)), "days": days,
            "audit": {"preregistration": json.loads(PFCP_AUDIT.read_text())["preregistration"]["file"],
                      "record": str(PFCP_AUDIT.relative_to(REPO))},
            "licence": "CC-BY-4.0", "licence_url": CC_BY,
            "attribution": ("G. Amponis, P. Radoglou-Grammatikis, G. Nakas, M. Zevgara, S. Giannakidou, S. Ouzounidis, "
                            "G. Kakamoukas and A. Sarigiannidis, '5GC PFCP Intrusion Detection Dataset', IEEE DataPort / Zenodo "
                            "7888347 (2023), doi:10.21227/e0gj-ev03, CC BY 4.0"),
            "modifications": "figures computed from the dataset's UPF flows by the pre-registered check; no flow is shipped"}


#: The three datasets' credits, each with where it is downloaded, its citation and its licence.
PFCP_DATASET_CREDITS = {
    "5g_attacks": {"dataset": "5G-Attacks", "licence": "Apache-2.0", "licence_url": "https://www.apache.org/licenses/LICENSE-2.0",
                   "download": "https://github.com/clem272001/5G-Attacks",
                   "citation": "5G-Attacks, three tshark exports of an Open5GS core with its labelling script, "
                               "github.com/clem272001/5G-Attacks at commit 9d0dac9d012e8635c353a785ace2dc9ce40b8968"},
    "sage5gc": {"dataset": "SAGE-5GC", "licence": "MIT", "licence_url": "https://opensource.org/license/mit",
                "download": "https://github.com/pralab/sage-5gc",
                "citation": "C. Manca, C. Scano, G. Piras, F. Brau, M. Pintor and B. Biggio, 'SAGE-5GC: Security-Aware "
                            "Guidelines for Evaluating Anomaly Detection in the 5G Core Network', arXiv:2602.03596v3 "
                            "(ITASEC 2026); code and data github.com/pralab/sage-5gc at commit "
                            "792012807b56b1eb68df6b6e55a2aacfc51747f8"},
    "ctd5g": {"dataset": "CTD5G", "licence": "GPL-3.0-or-later", "licence_url": "https://www.gnu.org/licenses/gpl-3.0.html",
              "download": "https://zenodo.org/records/15853959",
              "citation": "T. Hoger, P. Owezarski and D. Durand Nauze, CTD5G, Zenodo 15853959, version 1.0 (2025-07-10)"},
}


def pfcp_datasets() -> dict:
    """Three more 5G-core PFCP datasets and what their detectors may be reading: each figure from its committed record."""
    a = json.loads(ATTACKS5G.read_text())
    lengths: dict = {}
    for cap in a["arm_a_audit"].values():
        for cls, d in cap["ip_header_length_per_class"].items():
            for length, n in d.items():
                lengths.setdefault(cls, {}).setdefault(length, 0)
                lengths[cls][length] += n
    attack_classes = {"0": "flood", "1": "session deletion", "2": "session modification", "5": "UPF PDN-0 fault"}
    sage_split = a["arm_p_packet_level"]["S-SAGE"]["feature_sets"]

    def mean(e: dict) -> float:
        return e["auc"]["mean"] if isinstance(e["auc"], dict) else e["auc"]

    split = {fs: {m: r6(mean(sage_split[fs]["tests"]["test"][m])) for m in ("iforest", "hbos", "knn")}
             for fs in ("F-SAGE", "F-noIP")}
    s = json.loads(SAGE5GC.read_text())
    arms = {k: {m: r6(v["models"][m]["roc_auc"]) for m in ("HBOS", "IForest", "KNN")} for k, v in s["arms"].items()}
    h = json.loads(CTD5G_HEADER.read_text())
    combos = h["header_combinations"]
    requests_from = sum(v["packets"] for kind in combos.values() for v in kind["from_attacker"].values())
    mp_from = sum(n for kind in combos.values() for v in kind["from_attacker"].values()
                  for f, n in v["flags"] if f["mp"] == 1)
    benign_requests = {}
    for kind in combos.values():
        for mt, v in kind["from_attacker"].items():
            if mt in ("50", "52", "54"):
                benign_requests[mt] = {"packets": sum(n for _, n in v["benign_flags_of_this_type"]),
                                       "with_mp": sum(n for f, n in v["benign_flags_of_this_type"] if f["mp"] == 1)}
    det_a = h["detection_by_direction"]["A_type_and_flags"]
    return {"_generated_by": "scripts/export_outside_data_cards.py; do not edit by hand",
            "five_g_attacks": {
                "preregistration": a["preregistration"]["file"], "record": str(ATTACKS5G.relative_to(REPO)),
                "attack_packets_28_byte_header": sum(lengths[c].get("28", 0) for c in attack_classes),
                "attack_packets_other_header": sum(n for c in attack_classes for k, n in lengths[c].items() if k != "28"),
                "benign_packets_20_byte_header": lengths["-1"].get("20", 0),
                "benign_packets_other_header": sum(n for k, n in lengths["-1"].items() if k != "20"),
                "sage_split_auc_with_ip": split["F-SAGE"], "sage_split_auc_without_ip": split["F-noIP"]},
            "sage5gc_own_code": {
                "preregistration": s["preregistration"]["file"], "record": str(SAGE5GC.relative_to(REPO)),
                "reported_auc_with_robust_scaler": s["sage5gc"]["reported_auc_with_robust_scaler"],
                "as_published": arms["P1_as_published"], "ip_dropped_after_imputation": arms["P2_ip_dropped_after_imputation"],
                "ip_dropped_before_imputation": arms["P3_ip_dropped_before_imputation"],
                "selection": "each detector's parameters chosen by the AUC of its binary predictions on a validation "
                             "half of the test pool, attacks included"},
            "ctd5g": {
                "preregistration": h["preregistration"]["file"], "post_hoc": h["preregistration"]["post_hoc"],
                "record": str(CTD5G_HEADER.relative_to(REPO)), "structure_record": str(CTD5G_STRUCTURE.relative_to(REPO)),
                "attacker_requests": requests_from, "attacker_requests_with_mp": mp_from,
                "benign_requests_by_type": benign_requests,
                "type_and_flags_detection_from_attacker": sorted({round(v["from_attacker"]["detection_rate"], 4)
                                                                  for cap in det_a.values() for v in cap["per_type"].values()}),
                "type_and_flags_false_positive_rate": sorted({round(cap["false_positive_rate"], 4) for cap in det_a.values()})},
            "attribution": PFCP_DATASET_CREDITS,
            "modifications": "figures computed by this project's pre-registered checks, the CTD5G header counts by a post-hoc "
                             "addendum; no packet, address, row or file "
                             "from any of the three is shipped"}


def _kn(t: dict) -> list[int]:
    return [int(t["k"]), int(t["n"])]


def honest_checks() -> dict:
    """Batch 41's three checks on honest data, each pre-registered and frozen before it ran: P1 (a QBER monitor's false
    alarms on IrelandQCI's honest rows), P2 (the shipped QKD-attack detector with only its QBER input moved to honest
    commercial levels) and P4 (the shipped 5G-NIDD models on benign TLS 1.3 flows, X25519 against X25519MLKEM768)."""
    p1 = json.loads(HONEST_FALSE_ALARMS.read_text())
    p2 = json.loads(HONEST_QBER_SHIFT.read_text())
    p4 = json.loads(HONEST_PQ_TLS.read_text())
    fam = p1["primary"]
    light = {}
    for f in ("B0", "B50"):
        light[f] = {c.removeprefix("injected_"): {
            "alarms": _kn(v["T1"]), "raises": bool(v["T1"]["raises"]),
            "restored": bool(v["T2"]["restored"]) if v["T1"]["raises"] else None,
            # Batch 42: the recalibrated monitor's own count, and whether its 95% interval still excludes the nominal
            # rate, so a restoration that passes the rule only narrowly is shown as narrow.
            "recalibrated": _kn(v["T2"]),
            "recalibrated_interval_contains_nominal": bool(v["T2"]["interval_95_contains_alpha"]),
            "recalibrated_p_above_held_out": float(f"{v['T2']['p_above_T0']:.4g}") if "p_above_T0" in v["T2"] else None}
                    for c, v in fam[f]["shifted"].items()}
    levels = p2["decision_levels"]
    models = {"telecom_ids.qml": "forest", "telecom_ids.student": "student"}
    read_normal = {name: sorted({lv["M1"][key]["read_as_normal"] for lv in levels.values()})
                   for key, name in models.items()}
    m1 = p4["paths"]["decision"]["M1"]
    return {
        "false_alarms": {
            "preregistration": p1["preregistration"]["path"], "record": str(HONEST_FALSE_ALARMS.relative_to(REPO)),
            "families": p1["families"], "nominal_rate": p1["rules"]["alpha"],
            "level_per_test": float(f"{p1['rules']['level_per_test']:.4g}"),
            "held_out": {f: _kn(fam[f]["T0"]) for f in ("A", "B0", "B50")},
            "transients": {c: _kn(v["T1"]) for c, v in fam["A"]["shifted"].items()},
            "transients_raise": any(v["T1"]["raises"] for v in fam["A"]["shifted"].values()),
            "classical_light": light,
            "decision": {"H1": p1["decision"]["H1"], "H2": p1["decision"]["H2"]}},
        "qber_shift": {
            "preregistration": p2["preregistration"]["path"], "record": str(HONEST_QBER_SHIFT.relative_to(REPO)),
            "rows_per_level": p2["n_per_class"], "levels": sorted(r6(lv["level"]) for lv in levels.values()),
            "read_as_normal": read_normal,
            "levels_read_as_attack": {name: len(p2["decision"]["levels_read_as_attack"][key]) for key, name in models.items()},
            "decision": {"forest": p2["decision"]["H1_random_forest"], "student": p2["decision"]["H1s_student"]}},
        "pq_tls": {
            "preregistration": p4["preregistration"]["path"], "record": str(HONEST_PQ_TLS.relative_to(REPO)),
            "groups": p4["groups"], "sessions_per_group": p4["sessions_per_group"],
            "read_as_benign": {m: [int(m1[m][g]["read_as_benign"]) for g in ("A", "B", "C")] for m in m1},
            "client_bytes_median": p4["paths"]["decision"]["M3"]["SrcBytes"]["median"],
            "flow_tool": next(line.replace(" Version ", " ") for line in p4["runs"]["decision"]["lines"]
                              if line.startswith("Argus Version ")),
            "decision": p4["decision"]["H1"]},
        "attribution": {"irelandqci": {
            "dataset": "IrelandQCI QKD characterisation and coexistence measurements",
            "licence": p1["record"]["licence"], "licence_url": CC_BY,
            "download": f"https://doi.org/{p1['record']['doi']}",
            "citation": f"{p1['record']['attribution']}, Zenodo, doi:{p1['record']['doi']}"}},
        "modifications": "aggregate figures computed by this project's pre-registered checks; no row of any file is shipped",
    }


def _on_the_page(prereg: Path) -> tuple[str, str]:
    """The table title and the row label that a pre-registration's "On the page" section fixes, read from the frozen file."""
    section = prereg.read_text().split("\n## On the page\n", 1)[1].split("\n## ", 1)[0]
    flat = " ".join(section.split())
    title = re.search(r'table without axes \("([^"]+)"\)', flat)
    label = re.search(r"It is labelled: (.+?)\. Its figures come from", flat)
    if not (title and label):
        raise SystemExit(f"{prereg.name}: no table title or row label in its On the page section")
    return title.group(1), label.group(1)


def qsdc_models() -> dict:
    """QSDC extensions A, B and C (Round 86, batch 42; the owner's choice of 2026-12-10): three QSDC models whose security
    models differ from the downlink figure's, so they are kept off it and shown as a table without axes. Each was
    pre-registered and frozen before it ran; the post-hoc series of C stays in its record and is not shipped."""
    a = json.loads(QSDC_A.read_text())
    b = json.loads(QSDC_B.read_text())
    c = json.loads(QSDC_C.read_text())
    av, bv = a["values"], b["values"]
    fixed = [_on_the_page(REPO / r["preregistration"]) for r in (a, b, c)]
    if len({t for t, _ in fixed}) != 1:
        raise SystemExit("the three pre-registrations name different tables")
    return {
        "title": fixed[0][0],
        "squeezed_light": {
            "label": fixed[0][1],
            "preregistration": a["preregistration"], "record": str(QSDC_A.relative_to(REPO)),
            "highest_measured_loss_db": a["model"]["highest_measured_loss_db"],
            "capacity_at_highest_loss": [float(f"{v:.6g}") for v in av["capacity_at_eta"].values()],
            "squeezing_db": a["inputs"]["squeezing_db"], "stated_capacity": a["inputs"]["stated_capacity"],
            "stated_capacity_sd": a["inputs"]["stated_capacity_sd"],
            "block_from_stated_repetition": av["block_from_stated_repetition"], "stated_block": a["inputs"]["stated_block"],
            "stated_repetition": a["inputs"]["stated_repetition"],
            "repetition_from_stated_capacity": av["repetition_from_stated_capacity"],
            "repetition_difference": r6(a["known_difference"]["relative"]),
            "gate": [{"excess_noise": v["excess_noise"], "passed": v["passed"]} for v in a["gate"].values()],
            "checks_passed": sum(v is True for v in a["checks"].values()), "checks": len(a["checks"])},
        "two_way_eq10": {
            "label": fixed[1][1],
            "preregistration": b["preregistration"], "record": str(QSDC_B.relative_to(REPO)),
            "table2_ratio_range": [r6(min(p["ratio"] for p in b["table2"])), r6(max(p["ratio"] for p in b["table2"]))],
            "table2_within_rounding": sum(p["within_printed_rounding"] for p in b["table2"]), "table2_points": len(b["table2"]),
            "table2_outside_rounding_db": [p["loss_db"] for p in b["table2"] if not p["within_printed_rounding"]],
            "zero_capacity_loss_db": r6(bv["zero_capacity_loss_db"]), "stated_tolerance_db": b["stated_tolerance_db"],
            "table1": [{"loss_db": r["loss_db"], "stated_bps": r["stated_rate_bps"], "bound_bps": r6(r["rate_bound_bps"])}
                       for r in b["table1"].values()],
            "page_eq8_bracket_at_15_8_db": r6(bv["at_15_8_db"]["page_eq8_bracket"]),
            "eq10_bound_at_15_8_db_bps": r6(bv["at_15_8_db"]["eq10_rate_bound_bps"]),
            "checks_passed": sum(v is True for v in b["checks"].values()), "checks": len(b["checks"])},
        "qmf_frames": {
            "label": fixed[2][1],
            "preregistration": c["preregistration"], "record": str(QSDC_C.relative_to(REPO)),
            "frame_bits": c["frame_bits"],
            "series": {name: {k: s[k] for k in ("frames", "sent", "decoded", "delivered_bits", "stopped_at")}
                       for name, s in c["summary"].items()},
            "checks_passed": sum(v is True for k, v in c["checks"].items() if not k.startswith("6_")),
            "checks": sum(1 for k in c["checks"] if not k.startswith("6_"))},
        "attribution": {
            "zaunders": {"dataset": "Zaunders et al., arXiv:2612.07575 (2026)", "licence": "CC BY 4.0", "licence_url": CC_BY,
                         "download": "https://arxiv.org/abs/2612.07575",
                         "citation": "Zaunders et al., Practical quantum secure direct communications using squeezed light, arXiv:2612.07575 (2026)"},
            "zhang": {"dataset": "Zhang et al., Light Sci. Appl. 11, 83 (2022)", "licence": "CC BY 4.0", "licence_url": CC_BY,
                      "download": "https://doi.org/10.1038/s41377-022-00769-w",
                      "citation": "Zhang, Sun, Qi, Yin, Long and Lu, Light Sci. Appl. 11, 83 (2022), doi:10.1038/s41377-022-00769-w"}},
        "modifications": ("figures computed by this project's pre-registered checks from the papers' stated equations and "
                          "values; the two-way gain and gap are inferred, not stated; no figure from either paper is reproduced"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if a page file is not what this writes")
    args = ap.parse_args()
    bad = 0
    for name, build in (("busbra", busbra), ("satqkd", satqkd), ("pfcp", pfcp), ("pfcp_datasets", pfcp_datasets),
                        ("honest", honest_checks), ("qsdc_models", qsdc_models)):
        text = json.dumps(build(), indent=1) + "\n"
        path = OUT[name]
        if args.check:
            same = path.exists() and path.read_text() == text
            print(f"{path.relative_to(REPO)} {'is' if same else 'is NOT'} the record's")
            bad += not same
        else:
            path.write_text(text)
            print(f"wrote {path.relative_to(REPO)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
