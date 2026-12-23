/**
 * The regulatory clock, as data - one row per dated obligation, each with WHO it binds and HOW firm it
 * is. It replaces a 191-word paragraph whose dates were correct and whose scopes were easy to lose:
 * "CNSA 2.0 requires ... from 2027" binds national security systems only, EO 14412's contractor rule
 * is directed but not yet proposed, NIST IR 8547 is final (October 2026, doi:10.6028/NIST.IR.8547),
 * the 2029 dates are company targets, and the EU AI Act's transparency article for high-risk systems
 * is deferred. The scope travels with every date here, so no date can be quoted without it (the
 * user's wording policy: years as timeframes with their scope).
 *
 * Every row was read at its primary source on 2026-10-23/24, and the IR 8547, FAR, FIPS 140-2 and
 * Art. 50 rows again on 2026-10-30 - see `docs/pqc-roadmap.md` and the Round 58 table in
 * `docs/deliverable-verification.md` for the documents and sections.
 *
 * Read at whitehouse.gov on 2026-10-31 (Round 84): EO 14412 sec. 4(b) does not bind agencies by
 * itself - it directs the Director of OMB to "issue guidance requiring each agency to" move HVAs and
 * high impact systems to PQC key establishment by December 31, 2030 and to PQC signatures by
 * December 31, 2031 - and OMB M-26-15 (2026-06-24) is that guidance (Phase 3, 2028-2030; Phase 4,
 * 2031), so both rows name the two. The TLS 1.3 row is M-26-15 sec. 4: "Consistent with Executive
 * Order 14306, agencies must support Transport Layer Security (TLS) protocol version 1.3 or a
 * successor version as soon as practicable, but not later than January 2, 2030." EO 14306 (June 6,
 * 2025), sec. 2(d), rewrote EO 14144 sec. 4(f): its (ii) has the Director of NSA issue that
 * requirement for national security systems and the Director of OMB for the rest, and M-26-15
 * "does not apply to national security systems".
 *
 * RG30 (the owner's choice of 2026-12-03): the UK, Canada, Japan and G7 lanes, the EU's proposed NIS2 amendment and
 * NSA's advisory of 2026-12-02, each read in a browser at its primary source on 2026-12-03, with whom it binds; the
 * proposal, the G7 statement and the advisory bind no one, and their rows say so.
 *
 * RG32 (the owner's choice of 2026-12-06): Australia's ISM limits beyond 2030, the ECCG's Agreed Cryptographic Mechanisms
 * v3, the Commission's Quantum Act proposal (Art. 21, procurement) and the Monetary Authority of Singapore's consultation
 * on quantum-safe migration, each read in a browser at its primary source on 2026-12-06. The ISM controls date from its
 * December 2024 edition and stand in the December 2026 one; ACM v3 recommends and the Quantum Act and MAS's circular are
 * proposals, so none of these rows binds anyone today except as the ISM's own assessment framework.
 *
 * RG33 (the owner's choice of 2026-12-19): the root programs' P-256 dates, Singapore CSA's migration guidance, ASD's
 * planning milestones and EO 14412's two 270-day items, each read at its primary source on 2026-12-18 or 2026-12-19
 * (Apple's and Microsoft's in their own GitHub repositories, ASD's page in a browser). The three root programs share one
 * row on 2027-03-15 and the two 270-day items one row, so that labels a few weeks apart do not crowd one lane.
 */
/** "announced" (Round 86): a schedule its issuer states it will follow, in a final document that does not itself bind anyone. NIST IR 8547
 *  says "NIST will deprecate ... after 2030 and disallow ... after 2035", and "deprecated" there still means "may be used, but there is some
 *  security risk". The status comes from SP 800-131A, whose Rev. 3 is still a draft. */
/** "advice" (Round 86, RG30): guidance an authority issues that binds no one, such as NSA's advisory of 2026-12-02. */
export type Firmness = "in force" | "requirement" | "ordered" | "announced" | "draft" | "target" | "passed" | "deferred" | "advice";

export type Lane = "NIST" | "US federal" | "US NSS" | "EU" | "UK" | "Canada" | "Australia" | "Japan" | "Singapore" | "G7" | "Companies";

/** A primary source for a row: what the link names, and where it goes. */
export interface Source {
  label: string;
  url: string;
}

/**
 * Each instrument's primary source (checklist UX42, Round 86). The page cited every instrument below as
 * text only, so a reader who wanted to check a date had to search for it. Every URL was fetched on
 * 2026-11-02 and resolved: EUR-Lex answers a script with its challenge page (202), and NSA's media server
 * refuses scripts (403), so the CNSA 2.0 FAQ link is the one NSA's own Post-Quantum Cybersecurity
 * Resources page gives, read in a browser.
 */
export const SOURCES = {
  fips: { label: "NIST announcement", url: "https://www.nist.gov/news-events/news/2024/08/nist-releases-first-3-finalized-post-quantum-encryption-standards" },
  aiAct: { label: "AI Act, EUR-Lex", url: "https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng" },
  omnibus: { label: "Regulation (EU) 2026/1744", url: "https://eur-lex.europa.eu/eli/reg/2026/1744/oj/eng" },
  cmvp: { label: "NIST CMVP", url: "https://csrc.nist.gov/projects/cryptographic-module-validation-program" },
  m2615: { label: "OMB M-26-15", url: "https://www.whitehouse.gov/wp-content/uploads/2026/06/M-26-15-Execution-of-the-Migration-to-Post-Quantum-Cryptography.pdf" },
  eo14412: { label: "EO 14412, Federal Register", url: "https://www.federalregister.gov/documents/2026/06/25/2026-12909/securing-the-nation-against-advanced-cryptographic-attacks" },
  eo14306: { label: "EO 14306", url: "https://www.whitehouse.gov/presidential-actions/2025/06/sustaining-select-efforts-to-strengthen-the-nations-cybersecurity-and-amending-executive-order-13694-and-executive-order-14144/" },
  nisRoadmap: { label: "EU roadmap, European Commission", url: "https://digital-strategy.ec.europa.eu/en/library/coordinated-implementation-roadmap-transition-post-quantum-cryptography" },
  cnsa: { label: "NSA CNSA 2.0 FAQ", url: "https://media.defense.gov/2022/Sep/07/2003071836/-1/-1/0/CSI_CNSA_2.0__FAQ_v2.2.PDF" },
  ir8547: { label: "NIST IR 8547", url: "https://csrc.nist.gov/pubs/ir/8547/final" },
  cloudflare: { label: "Cloudflare, 3 Dec 2026", url: "https://blog.cloudflare.com/project-quantum-leap/" },
  google: { label: "Google", url: "https://blog.google/innovation-and-ai/technology/safety-security/cryptography-migration-timeline/" },
  // Read on 2026-12-18 (Round 86, batch 46, the 12-18 fact-check): NIST's statement of 2026-12-03 and Japan's Cybersecurity
  // Strategy, which the CBOM check's Japan row (actions/cbom-check/rules/japan.json) already cites.
  // RG33 (the owner's choice of 2026-12-19).
  appleRoot: { label: "Apple Root Program Policy v2.1", url: "https://github.com/apple/apple-root-program/blob/main/policy.md" },
  microsoftRoot: { label: "Microsoft Trusted Root Program, 4 Dec 2026", url: "https://github.com/TrustedRootProgram/Program-Requirements/blob/main/Announcements.md" },
  chromeP256: { label: "Chrome, 3 Dec 2026", url: "https://blog.google/security/keeping-https-connections-safe-in-chrome/" },
  csaSg: { label: "CSA Singapore, 14 Oct 2026", url: "https://www.csa.gov.sg/news-events/press-releases/csa-sets-out-quantum-safe-migration-timeline-for-organisations-and-launches-new-grant/" },
  asdPlanning: { label: "ASD, Planning for PQC", url: "https://www.cyber.gov.au/publication/planning-for-post-quantum-cryptography" },
  nistStatement: { label: "NIST statement, 3 Dec 2026", url: "https://www.nist.gov/pqc/nist-statement-implications-recent-research-cryptographic-security" },
  japanStrategy: { label: "Cybersecurity Strategy (Japanese)", url: "https://www.cyber.go.jp/pdf/policy/kihon-s/cs_strategy2025.pdf" },
  // RG30 (the owner's choice of 2026-12-03): each read in a browser on 2026-12-03.
  com202613: { label: "COM(2026) 13, EUR-Lex", url: "https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:52026PC0013" },
  nsaAdvisory: { label: "NSA CSA PP-26-4956", url: "https://media.defense.gov/2026/Dec/01/2004039413/-1/-1/0/CSA_Immediate_Actions_Push_Toward_PQC.PDF" },
  ncscTimelines: { label: "NCSC timelines", url: "https://www.ncsc.gov.uk/guidance/pqc-migration-timelines" },
  ncscStatement: { label: "NCSC, 2 Dec 2026", url: "https://www.ncsc.gov.uk/news/ncsc-advises-urgent-action-on-migration-to-post-quantum-cryptography" },
  tbsSpin: { label: "TBS SPIN", url: "https://www.canada.ca/en/government/system/digital-government/policies-standards/spin/migrating-government-canada-post-quantum-cryptography.html" },
  cccsRoadmap: { label: "CCCS ITSM.40.001", url: "https://www.cyber.gc.ca/en/guidance/roadmap-migration-post-quantum-cryptography-government-canada-itsm40001" },
  japanInterim: { label: "Interim summary (Japanese)", url: "https://www.cas.go.jp/jp/seisaku/pqc/pdf/report_202511.pdf" },
  g7ceg: { label: "G7 CEG statement", url: "https://home.treasury.gov/system/files/136/G7-CEG-Quantum-Roadmap.pdf" },
  // RG32 (the owner's choice of 2026-12-06): each read in a browser on 2026-12-06.
  asdIsm: { label: "ASD ISM, Dec 2026", url: "https://www.cyber.gov.au/ism/2026-12/guidelines-for-cryptography" },
  eccgAcm: { label: "ECCG ACM v3, ENISA", url: "https://certification.enisa.europa.eu/publications/eucc-guidelines-cryptography_en" },
  quantumAct: { label: "COM(2026) 965, EUR-Lex", url: "https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=COM:2026:965:FIN" },
  masP019: { label: "MAS P019-2026", url: "https://www.mas.gov.sg/-/media/mas-media-library/publications/consultations/trpd/2026/p019-2026-november-2026-consultation-paper-on-quantumsafe-migration-guidance-and-timelines-for-the-f.pdf" },
} as const satisfies Record<string, Source>;

export interface ClockRow {
  /** A stable name for the row, the end of its feed entry's tag URI (N1): set once, never reused or changed. */
  id: string;
  /** The day this row last changed here, its sources included (Japan time). The feed's entry updates on it, and
   *  tests/test_r86_regulatory_feed.py fails when a row changes and this day does not move. */
  changed: string;
  lane: Lane;
  /** A two-to-four-word label for the timeline marker. */
  short: string;
  /** ISO date, or a year when the source gives only a year. */
  when: string;
  /** Fractional year for the timeline axis. */
  t: number;
  instrument: string;
  binds: string;
  what: string;
  firmness: Firmness;
  /** The instrument's primary sources, linked beside it on the page. */
  sources: readonly Source[];
}

export const CLOCK: ClockRow[] = [
  { id: "nist-fips-203-205-final", changed: "2026-11-02", lane: "NIST", short: "FIPS 203-205 final", when: "2024-08", t: 2024.6, instrument: "NIST FIPS 203 / 204 / 205", binds: "standards",
    what: "ML-KEM, ML-DSA and SLH-DSA published as final standards", firmness: "in force", sources: [SOURCES.fips] },
  { id: "eu-nis2-pqc", changed: "2026-12-03", lane: "EU", short: "NIS2 PQC", when: "2026-01-20", t: 2026.05, instrument: "COM(2026) 13, a proposal amending NIS2 (procedure 2026/0012/COD)",
    binds: "no one: a Commission proposal still in the ordinary legislative procedure",
    what: "would add Art. 7(2)(k): each national cybersecurity strategy to include a policy for the transition to post-quantum cryptography", firmness: "draft", sources: [SOURCES.com202613] },
  { id: "canada-pqc-contract-clauses", changed: "2026-12-03", lane: "Canada", short: "PQC contract clauses", when: "2026-04-01", t: 2026.25, instrument: "TBS SPIN, Migrating the GC to PQC (effective 2025-10-09), 6.1 and 6.3.1",
    binds: "Government of Canada organisations under the Policy on Government Security, systems up to Protected B",
    what: "contracts with a digital component entered into after this date include PQC procurement clauses (ITSP.40.111 algorithms, CMVP-certified modules, cryptographic agility); a departmental migration plan by the same date", firmness: "in force", sources: [SOURCES.tbsSpin] },
  { id: "eu-ai-act-art-50", changed: "2026-12-03", lane: "EU", short: "AI Act Art. 50", when: "2026-08-02", t: 2026.58, instrument: "EU AI Act, Art. 50", binds: "EU: chatbots, synthetic content and deep fakes, emotion-recognition and biometric-categorisation deployers",
    what: "transparency obligations apply, the Act's general date of application; Art. 50(2) systems already on the market had until 2026-12-02 (Regulation (EU) 2026/1744), a transition that has ended; governance (Chapter VII) has applied since 2025-08-02", firmness: "in force", sources: [SOURCES.aiAct, SOURCES.omnibus] },
  { id: "nist-fips-140-2-historical", changed: "2026-11-05", lane: "NIST", short: "FIPS 140-2 historical", when: "2026-09-22", t: 2026.72, instrument: "NIST CMVP", binds: "US and Canadian federal agencies",
    what: "FIPS 140-2 certificates active until 2026-09-21 and on the CMVP Historical List from 2026-09-22: existing systems only; FIPS 140-3 for new systems that need validation", firmness: "passed", sources: [SOURCES.cmvp] },
  { id: "us-federal-agency-plans-due", changed: "2026-11-02", lane: "US federal", short: "agency plans due", when: "~2026-10-22", t: 2026.81, instrument: "OMB M-26-15", binds: "US federal agencies",
    what: "agency PQC migration plans due (120 days after 2026-06-24)", firmness: "passed", sources: [SOURCES.m2615] },
  { id: "eu-quantum-act-art-21", changed: "2026-12-06", lane: "EU", short: "Quantum Act Art. 21", when: "2026-11-25", t: 2026.9, instrument: "COM(2026) 965, a proposal for a Quantum Act (procedure 2026/0365/COD), Art. 21",
    binds: "no one: a Commission proposal still in the ordinary legislative procedure",
    what: "would require NIS2 public-administration entities, in procurements from six months after the act enters into force, to award contracts for the products and services it identifies only to those that support post-quantum cryptography and crypto-agility, with technical requirements set by implementing acts that take account of the ECCG's Agreed Cryptographic Mechanisms", firmness: "draft", sources: [SOURCES.quantumAct] },
  { id: "us-nss-nsa-advisory", changed: "2026-12-03", lane: "US NSS", short: "NSA advisory", when: "2026-12-02", t: 2026.92, instrument: "NSA CSA PP-26-4956, Immediate Actions to Push Toward Post-Quantum",
    binds: "no one: advice to national security system owners, operators and vendors",
    what: "advises accelerating the transition with six actions, from an inventory of where cryptography is used to containing what cannot yet be remediated, in line with EO 14412", firmness: "advice", sources: [SOURCES.nsaAdvisory] },
  { id: "eu-acm-v3", changed: "2026-12-06", lane: "EU", short: "ACM v3", when: "2026-12-03", t: 2026.93, instrument: "ECCG Agreed Cryptographic Mechanisms v3 (EUCC guidelines)",
    binds: "no one directly: recommendations for ICT products submitted to EUCC certification, addressed to developers and evaluators",
    what: "ML-KEM, FrodoKEM, ML-DSA, SLH-DSA, LMS and XMSS recommended; lattice-based KEMs shall be combined with a classical mechanism and ML-DSA should be, while hash-based signatures may stand alone; the highest possible ML-KEM parameter set, ML-KEM-1024 or ML-KEM-768", firmness: "advice", sources: [SOURCES.eccgAcm] },
  { id: "us-federal-far-proposal-due", changed: "2026-12-23", lane: "US federal", short: "FAR proposal due", when: "~2026-12-19", t: 2026.97, instrument: "EO 14412, sec. 6(c)", binds: "US federal contractors",
    what: "FAR Council ordered to publish, within 180 days of the order, a proposed rule amending the FAR to require covered contractors to comply by 2030-12-31 with NIST's FIPS, including all applicable FIPS incorporating PQC algorithms; no such proposed rule in the Federal Register as of 2026-12-23 (the 180 days ended 2026-12-19 without it)", firmness: "ordered", sources: [SOURCES.eo14412] },
  { id: "eu-first-steps", changed: "2026-11-24", lane: "EU", short: "EU first steps", when: "2026-12-31", t: 2027.0, instrument: "EU NIS CG PQC roadmap v1.1", binds: "EU Member States, as a roadmap they issued under a non-binding Commission Recommendation (2024-04-11), not law",
    what: "first steps; national roadmaps; planning and pilots initiated for high- and medium-risk use cases", firmness: "target", sources: [SOURCES.nisRoadmap] },
  { id: "us-nss-new-nss-acquisitions", changed: "2026-11-02", lane: "US NSS", short: "new NSS acquisitions", when: "2027-01-01", t: 2027.0, instrument: "CNSSP 15 (CNSA 2.0)", binds: "US national security systems ONLY",
    what: "CNSA 2.0 algorithms required in all new acquisitions", firmness: "requirement", sources: [SOURCES.cnsa] },
  { id: "australia-asd-plan", changed: "2026-12-19", lane: "Australia", short: "ASD plan", when: "end of 2026", t: 2027.0, instrument: "ASD, Planning for post-quantum cryptography (last reviewed 2025-09-22)",
    binds: "organisations, as ASD's advice; the ISM row carries the ISM's own limits",
    what: "a refined plan for the transition to PQC", firmness: "advice", sources: [SOURCES.asdPlanning] },
  { id: "companies-p256-ca-2027", changed: "2026-12-19", lane: "Companies", short: "P-256 CA keys", when: "2027-03-15", t: 2027.2, instrument: "Apple Root Program Policy v2.1 (effective 2026-12-10), section 1.7.1; Microsoft Trusted Root Program (4 December 2026); Chrome (3 December 2026, updated 11 December)",
    binds: "certificate authorities in those root programs, and the sites whose chains use them; Chrome's change leaves locally trusted private PKIs alone",
    what: "ECDSA P-256 CA keys stop being trusted: Apple blocks its program's P-256 CA certificates on this date, and from 2027-01-15 already requires that no subscriber certificate be signed with a P-256 key; Microsoft removes trust in P-256 roots in Windows on 2027-02-23 and in Edge on this date; Chrome intends to stop trusting P-256 CA keys in chains to its root store from this date", firmness: "announced", sources: [SOURCES.appleRoot, SOURCES.microsoftRoot, SOURCES.chromeP256] },
  { id: "us-federal-eo14412-270-days", changed: "2026-12-19", lane: "US federal", short: "CBOM elements, VDP rule", when: "~2027-03-19", t: 2027.21, instrument: "EO 14412, sec. 5(d) and sec. 6(d)",
    binds: "CISA with NIST (5(d), public guidance) and the FAR Council (6(d), a proposed rule for federal contractors)",
    what: "within 270 days of the order: CISA's public guidance on the minimum elements of a cryptographic bill of materials (5(d)), and a proposed FAR rule for contractor vulnerability disclosure programs that take reports of cryptographic vulnerabilities, including a lack of encryption and the use of non-FIPS-approved algorithms (6(d))", firmness: "ordered", sources: [SOURCES.eo14412] },
  { id: "companies-cloudflare-2027", changed: "2026-12-18", lane: "Companies", short: "Cloudflare 2027", when: "2027", t: 2027.5, instrument: "Cloudflare (3 December 2026)", binds: "its own products and internal infrastructure",
    what: "all Cloudflare products and their internal infrastructure fully post-quantum, brought forward from 2029", firmness: "target", sources: [SOURCES.cloudflare] },
  { id: "eu-art-13-deferred", changed: "2026-11-02", lane: "EU", short: "Art. 13 (deferred)", when: "2027-12-02", t: 2027.92, instrument: "EU AI Act, Art. 13 (Annex III)", binds: "EU high-risk AI systems",
    what: "transparency for high-risk systems - Chapter III Sections 1-3, which contain Art. 13, deferred by the AI Omnibus (Regulation (EU) 2026/1744, in force 27 Jul 2026)", firmness: "deferred", sources: [SOURCES.aiAct, SOURCES.omnibus] },
  { id: "singapore-mas-plans", changed: "2026-12-06", lane: "Singapore", short: "MAS plans", when: "2027-12-31", t: 2028.0, instrument: "MAS consultation paper P019-2026 (November 2026), a proposed circular",
    binds: "no one: a consultation; the proposed circular states supervisory expectations for financial institutions, not legally binding obligations",
    what: "financial institutions to have developed a quantum-safe migration plan; critical information infrastructure owners, domestic systemically important banks and NETS to submit theirs to MAS by 2027-06-30", firmness: "draft", sources: [SOURCES.masP019] },
  { id: "canada-systems-recorded", changed: "2026-12-03", lane: "Canada", short: "systems recorded", when: "2028-04-01", t: 2028.25, instrument: "TBS SPIN, 6.2.3 and 6.3.2 to 6.3.3",
    binds: "Government of Canada organisations under the Policy on Government Security, systems up to Protected B",
    what: "records of each IT system (TBS's APM tool or a comparable one) updated with its cryptographic details, algorithms and protocols; the plan updated and systems begin to migrate", firmness: "requirement", sources: [SOURCES.tbsSpin] },
  { id: "uk-discovery-done", changed: "2026-12-03", lane: "UK", short: "discovery done", when: "2028", t: 2028.5, instrument: "NCSC, Timelines for migration to PQC", binds: "UK organisations, as NCSC guidance, not law",
    what: "discovery and assessment complete; an initial migration plan built", firmness: "target", sources: [SOURCES.ncscTimelines] },
  { id: "eu-annex-i-deferred", changed: "2026-11-02", lane: "EU", short: "Annex I (deferred)", when: "2028-08-02", t: 2028.58, instrument: "EU AI Act (Annex I products)", binds: "EU high-risk AI in regulated products",
    what: "high-risk obligations for AI embedded in regulated products (deferred)", firmness: "deferred", sources: [SOURCES.aiAct, SOURCES.omnibus] },
  { id: "australia-asd-start", changed: "2026-12-19", lane: "Australia", short: "ASD start", when: "end of 2028", t: 2029.0, instrument: "ASD, Planning for post-quantum cryptography (last reviewed 2025-09-22)",
    binds: "organisations, as ASD's advice",
    what: "the transition to PQC commenced, starting with critical systems and data", firmness: "advice", sources: [SOURCES.asdPlanning] },
  { id: "companies-2029-targets", changed: "2026-12-18", lane: "Companies", short: "Google 2029", when: "2029", t: 2029.5, instrument: "Google", binds: "its own products",
    what: "Google sets its PQC migration timeline (Cloudflare, also at 2029 until 2026-12-03, moved its own to 2027: the row of that year)", firmness: "target", sources: [SOURCES.google] },
  { id: "us-federal-tls-1-3-support", changed: "2026-11-02", lane: "US federal", short: "TLS 1.3 support", when: "2030-01-02", t: 2030.0, instrument: "OMB M-26-15, sec. 4, under EO 14306 (EO 14144 sec. 4(f)(ii) as amended)", binds: "US federal agencies, not NSS (for NSS, EO 14306 has NSA issue the requirement)",
    what: "agencies support TLS 1.3 or a successor version as soon as practicable, and not later than this date", firmness: "requirement", sources: [SOURCES.m2615, SOURCES.eo14306] },
  { id: "australia-ism-limits", changed: "2026-12-06", lane: "Australia", short: "ISM limits", when: "after 2030", t: 2030.5, instrument: "ASD Information Security Manual (December 2026), ISM-0472, 0474, 0475, 0476, 1991 and 1995",
    binds: "systems assessed against ASD's Information Security Manual, as ASD guidance, not law",
    what: "DH, ECDH, ECDSA and RSA (for quantum computing) and ML-KEM-768 and ML-DSA-65 (for interoperability and maintainability) will not be approved beyond 2030; these controls date from the December 2024 edition", firmness: "announced", sources: [SOURCES.asdIsm] },
  { id: "nist-deprecate-rsa-ecc", changed: "2026-12-18", lane: "NIST", short: "deprecate RSA/ECC", when: "after 2030", t: 2030.5, instrument: "NIST IR 8547 (final, Oct 2026), Tables 2 and 4", binds: "use under NIST standards and guidelines; NIST's announced schedule (SP 800-131A Rev. 3, which sets transition status, is still a draft), binding on federal migration plans through OMB M-26-15",
    what: "all quantum-vulnerable public-key algorithms (RSA, ECDSA and EdDSA signatures; finite-field and elliptic-curve DH and MQV; RSA key establishment) deprecated: usable at the data owner's risk. The earlier EO 14412 / OMB M-26-15 dates for high value assets and high impact systems still apply. On 2026-12-03 NIST said it will soon release a revised and more aggressive deprecation timeline; none had appeared by 2026-12-18", firmness: "announced", sources: [SOURCES.ir8547, SOURCES.nistStatement] },
  { id: "us-federal-pqc-key-establishment", changed: "2026-11-05", lane: "US federal", short: "PQC key establishment", when: "2030-12-31", t: 2031.0, instrument: "EO 14412, sec. 4(b), via OMB M-26-15 (Phase 3)", binds: "US federal high-value assets and high impact systems (not NSS); OMB M-26-15 adds systems with highly sensitive data and systems an agency finds likely to be particularly vulnerable",
    what: "PQC key establishment", firmness: "requirement", sources: [SOURCES.eo14412, SOURCES.m2615] },
  { id: "us-nss-phase-out", changed: "2026-11-02", lane: "US NSS", short: "phase-out", when: "2030-12-31", t: 2031.0, instrument: "CNSSP 15 (CNSA 2.0)", binds: "US national security systems ONLY",
    what: "equipment that cannot support CNSA 2.0 phased out", firmness: "requirement", sources: [SOURCES.cnsa] },
  { id: "eu-high-risk-done", changed: "2026-11-24", lane: "EU", short: "high-risk done", when: "2030-12-31", t: 2031.0, instrument: "EU NIS CG PQC roadmap v1.1", binds: "EU Member States, as a roadmap they issued under a non-binding Commission Recommendation (2024-04-11), not law",
    what: "transition completed for high-risk use cases", firmness: "target", sources: [SOURCES.nisRoadmap] },
  { id: "uk-priority-done", changed: "2026-12-03", lane: "UK", short: "priority done", when: "by 2031-01-01", t: 2031.0, instrument: "NCSC, Timelines for migration to PQC; NCSC statement of 2026-12-02",
    binds: "UK organisations, as NCSC guidance, not law; the statement addresses those with high-value data, critical systems or complex dependencies",
    what: "highest-priority migration activities complete", firmness: "target", sources: [SOURCES.ncscTimelines, SOURCES.ncscStatement] },
  { id: "singapore-mas-critical", changed: "2026-12-06", lane: "Singapore", short: "MAS critical", when: "2030-12-31", t: 2031.0, instrument: "MAS consultation paper P019-2026 (November 2026), a proposed circular",
    binds: "no one: a consultation; the proposed circular states supervisory expectations for financial institutions, not legally binding obligations",
    what: "critical systems migrated to quantum-safe solutions; critical information infrastructure owners to complete their CII systems by 2029-12-31", firmness: "draft", sources: [SOURCES.masP019] },
  { id: "g7-critical-systems", changed: "2026-12-03", lane: "G7", short: "critical systems", when: "2030-2032", t: 2031.0, instrument: "G7 Cyber Expert Group statement (January 2026)",
    binds: "no one: the statement says it does not set guidance or regulatory expectations (financial sector)",
    what: "the most critical systems addressed, for example, in 2030-32", firmness: "target", sources: [SOURCES.g7ceg] },
  { id: "australia-asd-done", changed: "2026-12-19", lane: "Australia", short: "ASD done", when: "end of 2030", t: 2031.0, instrument: "ASD, Planning for post-quantum cryptography (last reviewed 2025-09-22)",
    binds: "organisations, as ASD's advice",
    what: "the transition to PQC completed", firmness: "advice", sources: [SOURCES.asdPlanning] },
  { id: "singapore-csa-cii", changed: "2026-12-19", lane: "Singapore", short: "CSA CII", when: "2031", t: 2031.5, instrument: "CSA's quantum-safe migration guidance (14 October 2026)",
    binds: "owners of Critical Information Infrastructure in Singapore, as CSA's guidance (MAS's draft circular sets its own date for financial institutions)",
    what: "the migration of CII systems to quantum-safe cryptography completed", firmness: "target", sources: [SOURCES.csaSg] },
  { id: "us-federal-pqc-signatures", changed: "2026-11-05", lane: "US federal", short: "PQC signatures", when: "2031-12-31", t: 2032.0, instrument: "EO 14412, sec. 4(b), via OMB M-26-15 (Phase 4)", binds: "US federal high-value assets and high impact systems (not NSS); OMB M-26-15 adds systems with highly sensitive data and systems an agency finds likely to be particularly vulnerable",
    what: "PQC digital signatures", firmness: "requirement", sources: [SOURCES.eo14412, SOURCES.m2615] },
  { id: "us-nss-all-nss-use", changed: "2026-11-02", lane: "US NSS", short: "all NSS use", when: "2031-12-31", t: 2032.0, instrument: "CNSSP 15 (CNSA 2.0)", binds: "US national security systems ONLY",
    what: "CNSA 2.0 mandatory for all use", firmness: "requirement", sources: [SOURCES.cnsa] },
  { id: "canada-high-priority-done", changed: "2026-12-03", lane: "Canada", short: "high priority done", when: "2031-12-31", t: 2032.0, instrument: "TBS SPIN, 6.3.6; CCCS ITSM.40.001",
    binds: "Government of Canada organisations under the Policy on Government Security, systems up to Protected B",
    what: "PQC migration of high-priority systems complete", firmness: "requirement", sources: [SOURCES.tbsSpin, SOURCES.cccsRoadmap] },
  { id: "singapore-mas-all", changed: "2026-12-06", lane: "Singapore", short: "MAS all systems", when: "2034-12-31", t: 2035.0, instrument: "MAS consultation paper P019-2026 (November 2026), a proposed circular",
    binds: "no one: a consultation; the proposed circular states supervisory expectations for financial institutions, not legally binding obligations",
    what: "the migration of all remaining systems to quantum-safe solutions complete", firmness: "draft", sources: [SOURCES.masP019] },
  { id: "nist-disallow-rsa-ecc", changed: "2026-12-18", lane: "NIST", short: "disallow RSA/ECC", when: "after 2035", t: 2035.5, instrument: "NIST IR 8547 (final, Oct 2026), Tables 2 and 4", binds: "use under NIST standards and guidelines; NIST's announced schedule (SP 800-131A Rev. 3, which sets transition status, is still a draft), binding on federal migration plans through OMB M-26-15",
    what: "all quantum-vulnerable public-key algorithms, RSA-3072 and P-256 included, disallowed; the revised timeline NIST announced on 2026-12-03 had not appeared by 2026-12-18", firmness: "announced", sources: [SOURCES.ir8547, SOURCES.nistStatement] },
  { id: "uk-migration-done", changed: "2026-12-03", lane: "UK", short: "migration done", when: "2035", t: 2035.5, instrument: "NCSC, Timelines for migration to PQC", binds: "UK organisations, as NCSC guidance, not law",
    what: "migration to PQC complete for all systems, services and products", firmness: "target", sources: [SOURCES.ncscTimelines] },
  { id: "japan-2035-target", changed: "2026-12-18", lane: "Japan", short: "2035 target", when: "2035", t: 2035.5, instrument: "Cybersecurity Strategy (23 December 2025), part III, 3 (3) 2, p. 37, and the liaison council's interim summary (November 2025)",
    binds: "Japanese government bodies, as the Strategy's aim and the interim summary state it; the roadmap is due in fiscal 2026, and a draft discussed by the council's working group on 2026-12-10 had not been published by 2026-12-18; no year is set for critical-infrastructure operators or companies",
    what: "aims, in principle, to complete the move of government bodies to PQC by 2035; the interim summary names mainly public-key cryptography as what is to be moved", firmness: "target", sources: [SOURCES.japanStrategy, SOURCES.japanInterim] },
  { id: "g7-overall-2035", changed: "2026-12-03", lane: "G7", short: "overall 2035", when: "2035", t: 2035.5, instrument: "G7 Cyber Expert Group statement (January 2026)",
    binds: "no one: the statement calls the range non-authoritative (financial sector)",
    what: "2035 as an overall target date, as current guidance often points to", firmness: "target", sources: [SOURCES.g7ceg] },
  { id: "singapore-csa-all", changed: "2026-12-19", lane: "Singapore", short: "CSA others", when: "2035", t: 2035.5, instrument: "CSA's quantum-safe migration guidance (14 October 2026)",
    binds: "other organisations in Singapore exposed to the quantum threat, encouraged by CSA",
    what: "the migration to quantum-safe cryptography completed", firmness: "target", sources: [SOURCES.csaSg] },
  { id: "eu-medium-risk-done", changed: "2026-11-24", lane: "EU", short: "medium-risk done", when: "2035-12-31", t: 2036.0, instrument: "EU NIS CG PQC roadmap v1.1", binds: "EU Member States, as a roadmap they issued under a non-binding Commission Recommendation (2024-04-11), not law",
    what: "medium-risk completed; low-risk \"completed as much as feasible\"", firmness: "target", sources: [SOURCES.nisRoadmap] },
  { id: "canada-all-systems-done", changed: "2026-12-03", lane: "Canada", short: "all systems done", when: "2035-12-31", t: 2036.0, instrument: "TBS SPIN, 6.3.7; CCCS ITSM.40.001",
    binds: "Government of Canada organisations under the Policy on Government Security, systems up to Protected B",
    what: "PQC migration of the remaining systems complete", firmness: "requirement", sources: [SOURCES.tbsSpin, SOURCES.cccsRoadmap] },
];
