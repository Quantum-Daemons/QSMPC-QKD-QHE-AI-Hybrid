// Three more 5G-core PFCP datasets, audited before any detector's figure on them is read (Round 86, batches 14 and 15;
// the owner's choice of 2026-11-29 to show it). Pre-registered in references/telecom-5g-attacks-pfcp-preregistration.md,
// references/telecom-sage5gc-own-code-preregistration.md and references/telecom-ctd5g-pfcp-structure-preregistration.md,
// the CTD5G header counts by its post-hoc addendum; scripts/export_outside_data_cards.py writes the file this reads, and
// every figure below is read from it.
import { useEffect, useState } from "react";
import CardExport from "./CardExport";
import StageBadge from "./StageBadge";

type Auc3 = { iforest: number; hbos: number; knn: number };
type AucCaps = { HBOS: number; IForest: number; KNN: number };
interface Credit { dataset: string; licence: string; licence_url: string; download: string; citation: string }
interface Audit {
  five_g_attacks: {
    preregistration: string; record: string; attack_packets_28_byte_header: number; attack_packets_other_header: number;
    benign_packets_20_byte_header: number; benign_packets_other_header: number;
    sage_split_auc_with_ip: Auc3; sage_split_auc_without_ip: Auc3;
  };
  sage5gc_own_code: {
    preregistration: string; record: string; reported_auc_with_robust_scaler: AucCaps; as_published: AucCaps;
    ip_dropped_after_imputation: AucCaps; ip_dropped_before_imputation: AucCaps; selection: string;
  };
  ctd5g: {
    preregistration: string; record: string; structure_record: string; attacker_requests: number;
    attacker_requests_with_mp: number; benign_requests_by_type: Record<string, { packets: number; with_mp: number }>;
    type_and_flags_detection_from_attacker: number[]; type_and_flags_false_positive_rate: number[];
  };
  attribution: Record<string, Credit>;
}

const f3 = (v: number) => v.toFixed(3);
const n0 = (v: number) => Math.round(v).toLocaleString("en-US");
const pct = (v: number) => `${(100 * v).toFixed(1)}%`;
const range = (xs: number[]) => (xs.length === 1 ? pct(xs[0]) : `${pct(Math.min(...xs))} to ${pct(Math.max(...xs))}`);

export default function PfcpDatasetsAuditCard() {
  const [d, setD] = useState<Audit | null>(null);
  useEffect(() => {
    let live = true;
    fetch(`${import.meta.env.BASE_URL}data/telecom/pfcp_datasets_audit.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then((j: Audit | null) => { if (live && j?.five_g_attacks && j?.ctd5g) setD(j); })
      .catch(() => undefined);
    return () => { live = false; };
  }, []);
  if (!d) return null;
  const a = d.five_g_attacks, s = d.sage5gc_own_code, c = d.ctd5g;
  const benign = Object.values(c.benign_requests_by_type);
  const benignRequests = benign.reduce((t, x) => t + x.packets, 0);
  const benignWithMp = benign.reduce((t, x) => t + x.with_mp, 0);
  const allBenignMp = benignWithMp === benignRequests;
  const rows = [
    { dataset: "5G-Attacks (an Open5GS core)",
      separates: `the IP header: all ${n0(a.attack_packets_28_byte_header)} flood, deletion, modification and PDN-fault packets ` +
        `carry 28 bytes (the attack tool's options), all ${n0(a.benign_packets_20_byte_header)} benign packets 20, and the ` +
        "dataset labels by that length",
      figure: `on SAGE-5GC's split, normal-only IForest scores AUC ${f3(a.sage_split_auc_with_ip.iforest)} with the IP fields ` +
        `and ${f3(a.sage_split_auc_without_ip.iforest)} without; HBOS ${f3(a.sage_split_auc_with_ip.hbos)} and ` +
        f3(a.sage_split_auc_without_ip.hbos) },
    { dataset: "SAGE-5GC's own code, on 5G-Attacks",
      separates: "its random-forest imputer reads the IP fields to fill the other columns",
      figure: `as published, HBOS ${f3(s.as_published.HBOS)} and IForest ${f3(s.as_published.IForest)} (its Table 3: ` +
        `${f3(s.reported_auc_with_robust_scaler.HBOS)} and ${f3(s.reported_auc_with_robust_scaler.IForest)}); the IP fields ` +
        `dropped after its imputation, ${f3(s.ip_dropped_after_imputation.HBOS)} and ${f3(s.ip_dropped_after_imputation.IForest)}; ` +
        `before it, ${f3(s.ip_dropped_before_imputation.HBOS)} and ${f3(s.ip_dropped_before_imputation.IForest)}. Its ` +
        "parameters are chosen with attack labels" },
    { dataset: "CTD5G (a free5GC core)",
      separates: `the PFCP header's MP (message priority) flag: ${c.attacker_requests_with_mp === 0 ? "none" : n0(c.attacker_requests_with_mp)} ` +
        `of the attacker's ${n0(c.attacker_requests)} requests carries it, ${allBenignMp ? "every one" : n0(benignWithMp)} of the ` +
        `${n0(benignRequests)} benign deletion, establishment and modification requests does`,
      figure: `message type and flags alone flag ${range(c.type_and_flags_detection_from_attacker)} of the packets from the ` +
        `attacker at a false-positive rate of ${range(c.type_and_flags_false_positive_rate)}` },
  ];
  const credits = Object.values(d.attribution);
  return (
    <div className="card" id="telecom-pfcp-datasets" style={{ marginTop: 14 }}>
      <h3>Three more 5G-core PFCP datasets, and what their detectors may be reading <StageBadge kind="offline" /></h3>
      <p className="small" style={{ marginTop: 4 }}>
        Each dataset was audited before any detector&apos;s figure on it was read. In all three the attacks can be told from
        benign traffic by how the attack tool builds its packets, so a detector&apos;s figure there may measure the tool
        rather than the attack. The page&apos;s own telecom models are not run on these datasets.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="table small">
          <thead><tr><th>Dataset</th><th>What tells the attacks apart</th><th>A detector&apos;s figure</th></tr></thead>
          <tbody>
            {rows.map((r) => <tr key={r.dataset}><td>{r.dataset}</td><td>{r.separates}</td><td>{r.figure}</td></tr>)}
          </tbody>
        </table>
      </div>
      <p className="muted small" style={{ marginTop: 6 }}>
        Pre-registered (<code>{a.preregistration}</code>, <code>{s.preregistration}</code>); the CTD5G header counts by a
        post-hoc addendum (<code>{c.preregistration}</code>). Records <code>{a.record}</code>, <code>{s.record}</code>,{" "}
        <code>{c.structure_record}</code> and <code>{c.record}</code>. Figures only: no packet, address or file from any of
        the three is shipped.
      </p>
      <p className="muted small" style={{ marginTop: 4 }}>
        Data: {credits.map((x, i) => (
          <span key={x.dataset}>{i ? "; " : null}{x.citation} (<a href={x.licence_url} target="_blank" rel="noreferrer">{x.licence}</a>)</span>
        ))}.
      </p>
      <CardExport name="telecom_ids-pfcp-datasets" label="the PFCP dataset audits" rows={rows} json={d} />
    </div>
  );
}
