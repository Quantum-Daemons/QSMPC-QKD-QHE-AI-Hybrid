"""Three checks against outside data reach their pages from their records (Round 86, batch 13).

The owner's choice of 2026-11-28: the BUS-BRA external test on the medical page, the SatQKD recomputation on the
satellite page and the PFCP held-out days on the telecom page. `scripts/export_outside_data_cards.py` writes each page's
file from its committed record; each card reads its file and types no figure. Held here: the files are what the script
writes from the records, their figures are the records', each carries its dataset's licence and credit, each card reads
its file and is placed on its page only, and none ships an image, a flow, a row or a per-patient figure.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
PAGE = (WEB / "src" / "pages" / "UseCasePage.tsx").read_text()
CARDS = {
    "BusbraExternalCard": ("medical_fl", "data/medical/busbra_external.json"),
    "SatqkdCheckCard": ("satellite_comms", "data/satellite/satqkd_check.json"),
    "PfcpHeldOutDayCard": ("telecom_ids", "data/telecom/pfcp_held_out_day.json"),
    "PfcpDatasetsAuditCard": ("telecom_ids", "data/telecom/pfcp_datasets_audit.json"),
    "HonestDataChecksCard": ("telecom_ids", "data/telecom/honest_data_checks.json"),
    "SatQsdcModelsCard": ("satellite_comms", "data/satellite/qsdc_models.json"),
}


def _page(rel: str) -> dict:
    return json.loads((WEB / "public" / rel).read_text())


def _record(name: str) -> dict:
    return json.loads((REPO / "docs" / "measurements" / name).read_text())


def test_each_page_file_is_what_the_script_writes_from_its_record() -> None:
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "export_outside_data_cards.py"), "--check"],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_figures_are_the_records() -> None:
    b, rec = _page("data/medical/busbra_external.json"), _record("medical-busbra-external-2026-11-28.json")
    assert b["images"] == rec["images"] == 1875 and b["patients"] == rec["patients"]
    for m in b["models"]:
        r = rec["models"][m["key"]]
        assert m["busbra_auc"] == round(r["busbra"]["auc"], 6) and m["breastmnist_auc"] == round(r["breastmnist_test_same_graph"]["auc"], 6)
    s, a = _page("data/satellite/satqkd_check.json"), _record("satellite-satqkd-key-length-2026-11-28.json")
    assert s["check_a"]["meets"] is a["check_a"]["meets"] is True
    assert s["check_a"]["keyed_equal"] == s["check_a"]["rows_with_a_key"]
    assert s["check_b_found_a_key"] is False and len(s["check_b_prime"]) == 4
    # The second addendum's Check B'' (SatQuMA's differences one at a time), each ratio its record's.
    c = _record("satellite-satqkd-key-length-b-double-prime-2026-11-28.json")
    assert c["check_b_prime_reproduced"] is True and len(s["addenda"]) == 2
    by = {(x["file"], x["dt_s"]): x["variants"] for x in c["check_b_double_prime"]["rows"]}
    for r in s["check_b_prime"]:
        v = by[(r["file"], r["half_window_s"])]
        assert r["key_ratio"] == round(v["b_prime"]["key_ratio"], 6)
        assert r["with_cap_key_ratio"] == round(v["a"]["key_ratio"], 6)
        assert r["with_cap_and_satellite_statistics_key_ratio"] == round(v["b"]["key_ratio"], 6)
        assert r["with_cap_statistics_and_slots_key_ratio"] == round(v["c"]["key_ratio"], 6)
        assert v["a"]["cap_single_photon_errors"] and not v["b_prime"]["cap_single_photon_errors"]
        assert v["c"]["window"] == "satquma_slots" and v["c"]["deviation"] == "chernoff"


def test_the_busbra_card_carries_the_second_site() -> None:
    """The owner's choice of 2026-11-29: BrEaST-Lesions-USG beside BUS-BRA, each AUC and interval its record's, the
    students' CKKS agreement on it the record's, and its credit on the card."""
    page = _page("data/medical/busbra_external.json")
    rec = _record("medical-breast-framing-normalisation-second-site-2026-11-28.json")["datasets"]["breast"]
    for m in page["models"]:
        w = rec["whole"][m["key"]]
        assert m["breast_auc"] == round(w["auc"], 6) and m["breast_auc_ci95"] == [round(x, 6) for x in w["auc_ci95"]]
    s2 = page["second_site"]
    assert s2["images"] == rec["images"] == 256 and s2["malignant"] == rec["malignant"]
    ck = rec["arm_s"]["ckks"]
    errors = [ck["medical_fl.student"]["page_context"]["largest_abs_logit_difference"]] + [
        v["largest_abs_logit_difference"] for v in ck["medical_fl.square_student"].values()]
    assert s2["ckks_largest_logit_error"] == max(errors) and s2["ckks_decisions_changed"] == 0
    assert "doi:10.7937/9WKK-Q141" in s2["attribution"]
    card = (REPO / "web" / "src" / "components" / "BusbraExternalCard.tsx").read_text(encoding="utf-8")
    assert "m.breast_auc" in card and "s2.attribution" in card


def test_the_busbra_card_carries_the_crop_retraining() -> None:
    """The owner's choice of 2026-11-29: a line on the BUSI-crop students, every figure their record's."""
    page = _page("data/medical/busbra_external.json")["crop_retraining"]
    rec = _record("medical-busi-crop-students-2026-11-29.json")["students"]
    for k, v in page["students"].items():
        r = rec[k]
        assert v["busbra_crops_auc_mean"] == round(r["over_seeds"]["busbra"]["mean"], 6)
        assert v["breast_crops_auc_mean"] == round(r["over_seeds"]["breast"]["mean"], 6)
        assert v["breastmnist_whole_frames_auc_mean"] == round(r["over_seeds"]["breastmnist_test"]["mean"], 6)
        assert v["published_busbra_crops_auc"] == round(r["published_on_the_same_crops"]["busbra"]["auc"], 6)
        assert v["criteria_held"] is all(r["criteria"].values())
    card = (REPO / "web" / "src" / "components" / "BusbraExternalCard.tsx").read_text(encoding="utf-8")
    assert "publish no licence" in card and "keeps its" in card


def test_the_pfcp_card_carries_the_audit_and_its_caveat() -> None:
    """The audit run after the held-out-day check: each day's label figures are the audit record's, and the card warns
    where the malicious flows carry the attack message no more often than the normal ones."""
    page = _page("data/telecom/pfcp_held_out_day.json")
    audit = _record("telecom-pfcp-audit-app-layer-normal-only-2026-11-29.json")["arm_a_audit"]
    by_attack = {}
    for run, v in audit.items():
        share = v["app"]["attack_counter"]["share_non_zero_per_label"]
        by_attack[run] = (round(share["Malicious"], 6), round(share["Normal"], 6))
    seen = sorted((x["labels"]["attack_message_in_malicious"], x["labels"]["attack_message_in_normal"]) for x in page["days"])
    assert seen == sorted(by_attack.values())
    for x in page["days"]:
        lab = x["labels"]
        assert lab["consistent_with_the_attack"] == (lab["attack_message_in_malicious"] > lab["attack_message_in_normal"])
    assert sum(not x["labels"]["consistent_with_the_attack"] for x in page["days"]) == 3
    card = (REPO / "web" / "src" / "components" / "PfcpHeldOutDayCard.tsx").read_text(encoding="utf-8")
    assert "Read these labels with care." in card and "consistent_with_the_attack" in card


def test_the_satellite_card_says_satquma_caps_and_the_page_does_not() -> None:
    """The owner's choice of 2026-11-28: the page keeps the papers' bound, the cap is a named option, and the card says so."""
    card = (REPO / "web" / "src" / "components" / "SatqkdCheckCard.tsx").read_text(encoding="utf-8")
    assert "SatQuMA caps; this page does not." in card
    assert "not resolved here" not in card
    for key in ("with_cap_key_ratio", "with_cap_and_satellite_statistics_key_ratio", "with_cap_statistics_and_slots_key_ratio"):
        assert f"r.{key}" in card, key
    p, pr = _page("data/telecom/pfcp_held_out_day.json"), _record("telecom-pfcp-held-out-day-2026-11-29.json")
    assert len(p["days"]) == 4 == len(pr["held_out_days"])
    assert sum(d["flows"] for d in p["days"]) == sum(v["held_out_rows"] for v in pr["held_out_days"].values())


def test_each_file_carries_its_licence_and_credit_and_no_row() -> None:
    for rel, credit in (("data/medical/busbra_external.json", "doi:10.1002/mp.16812"),
                        ("data/satellite/satqkd_check.json", "Zenodo 8101679"),
                        ("data/telecom/pfcp_held_out_day.json", "doi:10.21227/e0gj-ev03")):
        f = _page(rel)
        assert f["licence"] == "CC-BY-4.0" and credit in f["attribution"], rel
        text = json.dumps(f)
        assert not re.search(r"bus_\d{4}|Flow ID|Src IP|\b\d{1,3}(\.\d{1,3}){3}\b", text), rel
        assert (WEB / "public" / rel).stat().st_size < 8000, rel


def test_each_card_reads_its_file_types_no_figure_and_sits_on_its_page() -> None:
    for card, (page, rel) in CARDS.items():
        src = (WEB / "src" / "components" / f"{card}.tsx").read_text()
        assert rel in src, card
        body = src[src.index("export default function"):]
        assert not re.search(r"\b0\.\d{3,}\b", body), f"{card} types a figure"
        uses = re.findall(rf'usecase === "([a-z_]+)" && <{card} />', PAGE)
        assert uses == [page], (card, uses)


def test_the_pfcp_datasets_file_credits_each_dataset_and_ships_no_packet() -> None:
    """Batch 16, the owner's choice of 2026-11-29: three audited datasets, each credited with its own licence."""
    f = _page("data/telecom/pfcp_datasets_audit.json")
    assert set(f["attribution"]) == {"5g_attacks", "sage5gc", "ctd5g"}
    assert {c["licence"] for c in f["attribution"].values()} == {"Apache-2.0", "MIT", "GPL-3.0-or-later"}
    text = json.dumps(f)
    assert not re.search(r"\b\d{1,3}(\.\d{1,3}){3}\b", text), "an address in the page file"
    assert (WEB / "public" / "data" / "telecom" / "pfcp_datasets_audit.json").stat().st_size < 8000
    a, c = _record("telecom-5g-attacks-pfcp-2026-11-29.json"), _record("telecom-ctd5g-pfcp-structure-header-2026-11-29.json")
    assert f["five_g_attacks"]["attack_packets_other_header"] == 0 == f["five_g_attacks"]["benign_packets_other_header"]
    assert f["five_g_attacks"]["sage_split_auc_with_ip"]["iforest"] == round(
        a["arm_p_packet_level"]["S-SAGE"]["feature_sets"]["F-SAGE"]["tests"]["test"]["iforest"]["auc"]["mean"], 6)
    assert f["ctd5g"]["attacker_requests_with_mp"] == 0 and f["ctd5g"]["post_hoc"] is True
    assert c["preregistration"]["post_hoc"] is True


def test_the_honest_data_card_is_its_three_records() -> None:
    """Batch 42, the owner's choice of 2026-12-10: batch 41's P1, P2 and P4 on one telecom card, figures only."""
    f = _page("data/telecom/honest_data_checks.json")
    p1 = _record("irelandqci-honest-false-alarms.json")
    p2 = _record("telecom-qkd-detector-qber-shift.json")
    p4 = _record("nidd-pq-tls-flows.json")
    a = f["false_alarms"]
    assert a["decision"] == {"H1": "holds", "H2": "holds"} == {k: p1["decision"][k] for k in ("H1", "H2")}
    assert a["held_out"] == {"A": [1, 159], "B0": [2, 217], "B50": [3, 168]}
    assert a["transients_raise"] is False and len(a["transients"]) == 7
    raised = sorted(f"{fam}/injected_{c}" for fam, cs in a["classical_light"].items() for c, v in cs.items() if v["raises"])
    assert raised == sorted(p1["decision"]["raising"])
    # 12 dBm with no added fibre raises it too: the batch 41 checklist row first left it out.
    b0_12 = a["classical_light"]["B0"]["12dbm"]
    assert {k: b0_12[k] for k in ("alarms", "raises", "restored")} == {"alarms": [63, 441], "raises": True, "restored": True}
    # Restored under the rule, but narrowly: at 9 dBm with no added fibre, and only there, the recalibrated rate's 95%
    # interval still excludes the nominal 1% (batch 42 says so on the card).
    narrow = sorted(f"{fam}/{c}" for fam, cs in a["classical_light"].items() for c, v in cs.items()
                    if v["raises"] and v["restored"] and not v["recalibrated_interval_contains_nominal"])
    assert narrow == ["B0/9dbm"]
    b0_9 = a["classical_light"]["B0"]["9dbm"]
    assert b0_9["recalibrated"] == [9, 146] and b0_9["recalibrated_p_above_held_out"] == 0.005538
    assert a["level_per_test"] == 0.003333 < b0_9["recalibrated_p_above_held_out"]
    t2 = p1["primary"]["B0"]["shifted"]["injected_9dbm"]["T2"]
    assert (t2["k"], t2["n"], t2["interval_95_contains_alpha"], t2["restored"]) == (9, 146, False, True)
    assert a["classical_light"]["B0"]["3dbm"]["raises"] is False and a["classical_light"]["B50"]["12dbm"]["alarms"] == [200, 322]
    q = f["qber_shift"]
    assert q["decision"] == {"forest": "fails", "student": "fails"} and q["levels_read_as_attack"] == {"forest": 0, "student": 0}
    assert q["read_as_normal"] == {"forest": [398, 399], "student": [399, 400]} and q["rows_per_level"] == 400
    assert q["levels"] == sorted(round(v["level"], 6) for v in p2["decision_levels"].values())
    t = f["pq_tls"]
    assert t["decision"] == p4["decision"]["H1"] == "fails" and t["sessions_per_group"] == 200
    assert t["read_as_benign"] == {m: [200, 200, 200] for m in ("telecom_ids.nidd", "telecom_ids.nidd_federated",
                                                                "telecom_ids.square_network")}
    assert t["client_bytes_median"] == {"A": 1130.0, "B": 2306.0, "C": 2418.0} and t["flow_tool"] == "Argus 5.0.4"
    credit = f["attribution"]["irelandqci"]
    assert credit["licence"] == "CC BY 4.0" and credit["download"] == "https://doi.org/10.5281/zenodo.21792844"
    text = json.dumps(f)
    assert not re.search(r"\b\d{1,3}(\.\d{1,3}){3}\b|Flow ID|Src IP|SrcAddr|DstAddr", text), "an address or a row"
    assert (WEB / "public" / "data" / "telecom" / "honest_data_checks.json").stat().st_size < 8000


def test_the_qsdc_models_card_is_its_three_records() -> None:
    """Batch 42, the owner's choice of 2026-12-10: QSDC extensions A, B and C in one table without axes."""
    f = _page("data/satellite/qsdc_models.json")
    a, b, c = (_record(n) for n in ("satellite-qsdc-zaunders.json", "satellite-qsdc-zhang2022.json", "satellite-qsdc-qmf-frames.json"))
    s = f["squeezed_light"]
    assert s["capacity_at_highest_loss"] == [float(f"{v:.6g}") for v in a["values"]["capacity_at_eta"].values()]
    assert s["block_from_stated_repetition"] == s["stated_block"] == 133268 and s["repetition_from_stated_capacity"] == 61047
    assert s["checks_passed"] == s["checks"] == 7 and [g["passed"] for g in s["gate"]] == [True, False, True]
    t = f["two_way_eq10"]
    assert (t["table2_within_rounding"], t["table2_points"], t["checks_passed"], t["checks"]) == (5, 6, 4, 5)
    assert t["zero_capacity_loss_db"] == round(b["values"]["zero_capacity_loss_db"], 6) and t["page_eq8_bracket_at_15_8_db"] < 0
    assert t["table2_outside_rounding_db"] == [5.1]
    q = f["qmf_frames"]
    assert q["series"]["better"]["stopped_at"] == 0 and q["series"]["flat"]["decoded"] == 40
    # The title and each row's label are the ones the frozen pre-registrations fix, word for word.
    for key, rec in (("squeezed_light", a), ("two_way_eq10", b), ("qmf_frames", c)):
        page = (REPO / rec["preregistration"]).read_text().split("\n## On the page\n", 1)[1].split("\n## ", 1)[0]
        flat = " ".join(page.split())
        assert f'table without axes ("{f["title"]}")' in flat
        assert f"It is labelled: {f[key]['label']}. Its figures come from" in flat
    assert f["title"] == "QSDC models not on this figure"
    assert (q["checks_passed"], q["checks"]) == (5, 6) and "post_hoc" not in json.dumps(q)
    assert c["checks"]["4_frame_0_prepares"] is False
    assert {x["licence"] for x in f["attribution"].values()} == {"CC BY 4.0"}
    assert (WEB / "public" / "data" / "satellite" / "qsdc_models.json").stat().st_size < 8000

