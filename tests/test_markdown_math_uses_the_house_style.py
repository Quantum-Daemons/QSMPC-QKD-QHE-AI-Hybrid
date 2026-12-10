"""Markdown mathematics uses the house form, and published documents carry no special symbols.

WHY THIS EXISTS

Round 55 set the house style for GitHub-rendered Markdown: display equations in `$$...$$`, inline
in `` $`...`$ ``, the code-span form. Inside the backticks Markdown leaves the content alone, while in
a plain `$...$` it may first read `\\{`, `\\\\` or a pair of underscores as its own syntax. Nothing
enforced it, and by Round 72 it had drifted: the Round 70 and 72 sections of the register used plain
inline math, and so did README, `docs/architecture.md` and `references/REFERENCES.md`.
`$L_{\\tilde V} = 15n^2 - 43n + 14 + (2n-3)L_R$` carried two underscores, the case the form exists
for. Round 73 converted 22 plain sites, and 30 pieces of mathematics that had been typed as prose.

Separately, the user asked that README and the other Markdown documents avoid special symbols where
possible. They are ASCII except for the cases allowed below, each with its reason.

WHAT IS ASSERTED

- No plain single-dollar math in any tracked Markdown that GitHub renders. Fenced blocks, indented
  code blocks and code spans of any length are skipped. A shell `"$n"` inside an indented block is
  not mathematics, and neither is a `$` quoted inside a double-backtick span.
- No GitHub-only `` $`...`$ `` in the Markdown that Hugging Face renders (model cards and the Space
  card), where it would show literally.
- No non-ASCII character in tracked Markdown except the allowed cases.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: Rendered by Hugging Face, not GitHub.
HF_RENDERED = ("models/", "spaces/")

#: (file, character) -> why it stays.
ALLOWED_NON_ASCII = {
    ("docs/verification-log.md", "\u2014"):
        "quotes the page's own text, which uses an em dash",
}

_MATH_SPAN = re.compile(r"\$`[^`]*`\$")
_CODE_SPAN = re.compile(r"(`+)(.+?)\1")
_PLAIN_INLINE = re.compile(r"(?<![\$\\])\$(?!\$)([^\$\n]+?)(?<!\\)\$(?!\$)")


def _ls(*flags: str) -> list[str]:
    return subprocess.run(["git", "ls-files", *flags, "*.md"], cwd=REPO, check=True,
                          capture_output=True, text=True).stdout.split()


def _markdown() -> list[str]:
    # Tracked files the working tree still has. A file deleted but not yet committed stays in the
    # index, and reading it raised FileNotFoundError: Round 84 deleted the two 9-wire QCNN model
    # cards, and both tests below failed on a file that can carry no symbol at all. The floor is
    # unchanged, so an empty listing still fails.
    gone = set(_ls("--deleted"))
    out = [f for f in _ls() if f not in gone]
    assert len(out) > 40, f"only {len(out)} tracked Markdown files; the listing is looking at nothing"
    return out


def _prose_lines(text: str):
    """(line number, line with math spans and code spans removed), outside every code block."""
    fence = False
    for n, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
            continue
        if fence or line.startswith(("    ", "\t")):
            continue
        line = _MATH_SPAN.sub(" MATH ", line)
        yield n, _CODE_SPAN.sub(" CODE ", line)


def test_github_markdown_has_no_plain_inline_math() -> None:
    bad = []
    for f in _markdown():
        if f.startswith(HF_RENDERED):
            continue
        for n, line in _prose_lines((REPO / f).read_text(errors="replace")):
            for m in _PLAIN_INLINE.finditer(line):
                body = m.group(1)
                if re.fullmatch(r"\s*\d[\d,.]*\s*", body):
                    continue                     # an amount between two dollar signs, not math
                bad.append(f"{f}:{n}: ${body}$")
    assert not bad, (
        "plain inline math, which Markdown may rewrite before it is rendered; use the house form "
        "$`...`$:\n  " + "\n  ".join(bad[:30]))


#: A formula typed as prose (Round 86): a power, a one-letter subscript, a root or a logarithm written as
#: a call, an inequality, a plus-minus or an absolute value, outside every math span. The test above
#: catches math in the wrong delimiters; these are formulas with none, which Round 86 found 88 of in the
#: tracked documents, most in the register. A quotation keeps its source's own typing, so text in double
#: quotes and blockquote lines are not read, nor are code, math spans and display blocks.
#: Batch 25 (2026-12-03) added scientific notation typed as prose (5.96e-08 for $`5.96 \times 10^{-8}`$), 28 of
#: them in the register; a short token with a digit both sides of an "e", such as a commit id (3393e48), is not one.
#: It added, too, a product of numbers (28x28, 224 x 224) and a one-letter equality (S = 2.66, c = 0.5), which the
#: batch wrote as $`28 \times 28`$ and $`S = 2.66`$; hex (0x00) and a letter inside a URL's query are not read.
_PROSE_FORMULA = {
    "power": re.compile(r"(?<![\w/.-])(?:\d+|[A-Za-z]|\))\^[-+]?(?:\d+|[A-Za-z]\w*|\{[^}]*\}|\([^)]*\))"),
    "subscript": re.compile(r"(?<![\w/.`-])[A-Za-z]_(?:[a-z0-9]|\{[^}]*\})(?![\w/])"),
    "root or logarithm": re.compile(r"\b(?:sqrt|log2|log10|ln)\("),
    "inequality": re.compile(r"(?<=\s)(?:<=|>=|!=)(?=\s)"),
    "plus-minus": re.compile(r"(?<!\w)\+/?-\s?\d"),
    "absolute value": re.compile(r"(?<![|\w])\|[a-zA-Z][\w ]{0,12}\|(?![|\w])"),
    "scientific notation": re.compile(r"(?<![\w.$/-])(?:\d+\.\d+e[-+]?\d+|\d+e[-+]\d+|\d{1,2}e\d{1,2})(?![\w]|\.\d)"),
    "product": re.compile(r"(?<![\w.#/,-])(?!0x)\d+(?:\.\d+)?(?:\s?x\s?\d+(?:\.\d+)?)+(?![\w])"),
    "one-letter equality": re.compile(r"(?<![^\s(])[A-Za-z]\s?=\s?-?\d"),
}
_QUOTED = re.compile(r'"[^"]*"')


def _prose_paragraphs(text: str):
    """(first line, paragraph) of prose: code, math spans, display blocks and quotations removed."""
    fence = display = False
    buf: list[str] = []
    start = 0

    def flush():
        para = "\n".join(buf)
        para = _MATH_SPAN.sub(" MATH ", para)
        para = re.sub(r"(`+)(.+?)\1", " CODE ", para, flags=re.S)
        return start, _QUOTED.sub(" QUOTE ", para)

    for n, line in enumerate(text.splitlines(), 1):
        bare = line.strip()
        if bare.startswith(("```", "~~~")):
            fence = not fence
        elif bare == "$$":
            display = not display
        elif not (fence or display or line.startswith(("    ", "\t")) or bare.startswith((">", "|---"))
                  or (bare.startswith("$$") and bare.endswith("$$"))) and bare:
            if not buf:
                start = n
            buf.append(line)
            continue
        if buf:
            yield flush()
            buf = []
    if buf:
        yield flush()


def _prose_formulas(text: str) -> list[str]:
    return [f"{n}: {name} {m.group(0)!r}" for n, para in _prose_paragraphs(text)
            for name, pat in _PROSE_FORMULA.items() for m in pat.finditer(para)]


def test_the_prose_formula_detector_sees_one_and_skips_quotes_and_code() -> None:
    """Without this, a detector that matches nothing would pass the test below."""
    sample = ("A mask of 2^30 hides x_k, and S = 2 sqrt(2) holds when p <= 1, within +/- 0.4 of |B|, to 1e-9, at 1x1x28x28.\n\n"
              'Quoted: "rises with n >= 15" and "within 1e-9". Code: `2^30`, `1e-9` and $`2^{30}`$.\n\n'
              "> A quote: 2^30.\n\nMerged as 3393e48, and 2818e31 too, at 1.5, mode 0x00, see https://a.org/?q=1.\n\n"
              "$$\nC_s = 10^{-5}\n$$\n")
    names = sorted({hit.split()[1] for hit in _prose_formulas(sample)})
    assert names == ["absolute", "inequality", "one-letter", "plus-minus", "power", "product", "root", "scientific",
                     "subscript"], names
    assert all(hit.startswith("1:") for hit in _prose_formulas(sample)), _prose_formulas(sample)


#: Frozen texts, each with the SHA-256 it is frozen at. A pre-registration's bytes are pinned by its trainer
#: (`PREREG_SHA256`) and were committed before its run, so retypesetting one after the run would be an edit to a
#: pre-registration with its results known. The exemption covers that file at that hash only and lapses, failing below,
#: the moment the file changes.
FROZEN = {
    # "clipped to +-10": committed 2026-11-25 (731d175) before this test read it, the finance square student's run
    # under it the same day.
    "references/finance-square-student-preregistration.md":
        "9ac9039309cbf6bfa53b76fcbe749f817a3d25839419670e99413eb14d49759e",
    # F7b: committed 2026-11-25 before any of its seeds was trained. It needs no exemption (it passes the checks above)
    # and is listed so that no edit reaches it before its trainer pins the same hash.
    "references/finance-square-student-page-preregistration.md":
        "388a1668b82b8e9011539511efcbc3887b053a2e0e60022040c4054eee60492f",
    # The finance QCNN on AMLworld: committed 2026-11-25 before any input was scored for selection or any circuit trained.
    # The satellite threshold comparison: committed 2026-11-25 before any threshold was fitted or any test window scored.
    "references/satellite-threshold-calibration-preregistration.md":
        "a2436cde71d939c32b7d67f895f892fd0012262f1c7a1fb3a39505d85a153d65",
    # The 5G-NIDD CKKS student: committed 2026-11-25 before any student was trained.
    "references/telecom-nidd-ckks-student-preregistration.md":
        "b356193c073606ffa2ef8aa66b2cfa5ac3b9dcf679bd3b558ce4d0c44de5d34d",
    # The finance QCNN on AMLworld: frozen on 2026-11-26 as 5a411b05d7e19843...; the commit id it cites was renamed by the
    # history rewrite of 2026-12-01, which is the only change (docs/deliverable-verification.md, the third rewrite).
    "references/finance-qcnn-amlworld-preregistration.md":
        "d7fc978fe11d71366759688db362510638179503a551734f3d4bb7a8dffa48de",
    # Federated learning across 5G-NIDD's two base stations: committed 2026-11-26 before any of its models was trained.
    "references/telecom-nidd-federated-preregistration.md":
        "5e3a137bfb4c0382ce626bb733531f94b9a505b7ec93e8500bdad8122affff0d",
    # The downlink against Jinan-1's measured pass: committed 2026-11-26 (ed87d86) before any model figure was set beside
    # the data, its addendum (142f803) before the comparison ran, and addendum 2 after it, saying the windows failed and
    # naming the post-hoc analysis as post hoc.
    "references/satellite-jinan1-pass-preregistration.md":
        "11665e2b800dd3f921d9b4bf5122252354e95d85fe773e64130c4ae284ae1984",
    # The Jinan-1 pass's second analysis: committed 2026-11-26 before any of its figures was computed.
    "references/satellite-jinan1-pass-v2-preregistration.md":
        "ddaea49f1f277ef457af9d41c1a775b4134daf0c8aec0dec73ee40b8b338292e",
    # The finance QCNN's fair comparison: committed 2026-11-26 (c54492f) before any of its arms ran, and its addendum
    # (arm 5 on the GPU) before any figure of that arm.
    "references/finance-qcnn-amlworld-comparison-preregistration.md":
        "d9badf51de4834ca2e07e386447d34513a24bc61f32bb1169f3256a16bbc9d31",
    # The tensor-network checks of the medical, telecom and satellite QCNNs: committed 2026-11-26 (a472b6b) before any
    # ran, and its addendum the same day after the first run, which traced in single precision (see the addendum).
    "references/qcnn-tensor-network-checks-preregistration.md":
        "07647cb60c7d3b8430eec6fd516c75ca4ec27e2885f3ce1abebd6e623c81aebf",
    # The encrypted predictor of 3D folding divergence (D1): committed 2026-11-26 (d44f67d) before any model was fitted
    # or any genotype fetched; its addenda (individuals with no value in a window, 29c1e4f; variants with no effect)
    # before any figure was computed.
    "references/genomics-3d-divergence-preregistration.md":
        "2e93f4fab32d8f2852c7b5be59284460e3d5488533adc2cd491e0261222884c2",
    # Round 86's batch 8, the owner's choices of 2026-11-27. The 3D nodule student at each step: committed (f9f9a5b)
    # before any figure, its addendum (5209c5d, the AUC check at two pairs' worth) before any of its figures was read.
    "references/medical-nodule3d-reporting-preregistration.md":
        "90bdaac561b78722626c50e7e5a414d1187d30b684753a10543ea9179432d268",
    # 5G-NIDD over eight Dirichlet-split clients with a 1D-CNN baseline: committed (f9f9a5b) before any partition.
    "references/telecom-nidd-dirichlet-preregistration.md":
        "0551ea0242bd6a698991c6d555761fd78a147dfb0b29479f6d015c16ec3ebb19",
    # The DeFi QCNN on Aave v3: committed (b6ad0a7) before the download, its addendum (d6951ee) before any label and its
    # second (42f0346, arm 2 on the GPU) before any QCNN run.
    "references/defi-qcnn-aave-v3-preregistration.md":
        "af2cc309b6aa3d69b45c3474a6c8d39ce6eadd332baa87a502a98e2166902110",
    # Round 86's batch 9, the owner's choices of 2026-11-27 (four panels): the 5G-NIDD models under leakage-aware
    # protocols, committed before any model was fitted under them.
    "references/telecom-nidd-clean-protocols-preregistration.md":
        "7d4feebfdccb8c2626e614445999ef48ac23dff2c8071f20b2fb1140d5750aed",
    # Round 86's batch 12, the owner's choices of 2026-11-27 and 2026-11-28. The telecom square network: committed
    # (0982f93) before any of its seeds was trained, and its addendum on the run-to-run spread before its measurement.
    "references/telecom-nidd-square-student-preregistration.md":
        "e23f2515e064475d558ccf07fa6695071e10843d168caa88db1f0bfebd00cdb4",
    "references/telecom-nidd-square-student-preregistration-addendum-spread.md":
        "dabdd902f2c67a1c97cc696f9acf395bd680bb0bd02ad8d5e0ca5d5593794271",
    # The four checks against outside data: committed (e240a79) before any figure, and run as frozen. The BUS-BRA text
    # names a CKKS scale as 2^40 and the SatQKD text writes SatQuMA's Eq. (2) and a transmittance as prose, so these two
    # need the exemption; the SatQKD addendum (3566301) was written after its check B's result, and says so.
    "references/medical-busbra-external-test-preregistration.md":
        "33b3e5abc0c15ef590a0d3e6536abbc750393ae7515495b7459e82b1a06b38c2",
    "references/satellite-satqkd-key-length-preregistration.md":
        "fba1775109a21ba2e9f76bde55758995938cc79f1927eae0a3263b7c97ca70d7",
    "references/satellite-satqkd-key-length-preregistration-addendum-loss.md":
        "2186bb42575ff2e876c39a4895b86cf72bb35659e59787a68733153686f9f76f",
    "references/defi-red-liq-liquidation-arithmetic-preregistration.md":
        "8fc961e67158e0a991dbd119e0d3607932d80d2c4d5ee334ed6a2ce41bf16b04",
    "references/telecom-pfcp-held-out-day-preregistration.md":
        "bf469fc90783dd3f7ef9f090b1678c9ecfd49eb921521322996dc0b97d62bebe",
    # Batch 25 (2026-12-03), when scientific notation joined the checks: three texts that write it as prose and are
    # frozen. The satellite QCNN and its tree network: committed 2026-11-24 (f8616aad) before any training, its addenda
    # 1 to 3 before the figures they govern and addendum 4 after the runs, saying so.
    "references/satellite-qcnn-tn-preregistration.md":
        "88cf1eee4ea097f1bf2fd5688eccb148131969ebb4f16f6bee1d69bcdb53d825",
    # The medical encoder with an encrypted square head, first and second: each committed on 2026-11-30 (6027452b,
    # 3a78310c) before any of its arms ran, its trainer pinning the same hash.
    "references/medical-encoder-head-preregistration.md":
        "14aa1a9817513e6302e0764b84ec2f15ffe18530e5895078c5a20ed54a68facb",
    "references/medical-encoder-head-second-preregistration.md":
        "c3ef98464e4507d2817b21bb4bdc2a48c88b266e0f3d7d2c0ee5448b6ef16692",
    # And six that write a product of numbers (28x28) or a one-letter equality (C = 10) as prose: the medical square
    # student (committed 2026-11-19, 2818e319, and corrected before any run, ab2a58f2), the 3D nodule square student
    # (2026-11-24, 846bc841, before any label was counted), the BreastMNIST framing and second-site checks (2026-11-28,
    # b0e2cdc5), the students on BUSI's crops (2026-11-29, aadfe50c), the four square networks' telecom QKD student
    # (2026-11-29, 63004e74) and R1b on two unseen sites (2026-11-30, 0605f547), each before any of its runs and all but
    # the first pinned by its script at the same hash.
    "references/medical-square-student-preregistration.md":
        "c8a8b5d5427b42e0fde137177872d525d9773fa780dd9248e802cbb6489667b5",
    "references/medical-nodule3d-square-student-preregistration.md":
        "9f6ec0871b5c3aa2c1d2064923c1f61fcf556d30485d0f35f6a01f1c97c8c7e5",
    "references/medical-breast-framing-normalisation-second-site-preregistration.md":
        "e986882ad2ff663711cd55321327b8e1812909613cf088c14f5feb337583c081",
    "references/medical-busi-crop-students-preregistration.md":
        "e167dbc0227404d5f0ba87fa34f8b960e5ab41f75159d11e17d9c1d3988e008c",
    "references/telecom-qkd-square-student-preregistration.md":
        "c3767540a5befb4ca24ac09008ceebb3e55b1dc53c2e6a6f4f2ace2c40e0f2fe",
    "references/medical-r1b-external-sites-preregistration.md":
        "081d41734fb9c38debccfb83bea1783c3cae8ce6826426db14f4ece8fe0b1567",
    # The published QSDC points against the satellite page's formulas: committed 2026-12-10 (e35157e6) before any point
    # was computed. Its "10 log10(...)" is prose because it was written untracked, where this test does not read, and the
    # file is kept as frozen rather than retypeset after its first points were read.
    "references/satellite-qsdc-published-points-preregistration.md":
        "13250dd81271884e529a7efffae9d9e7168b23b7ff3d2956ed5ed23466a82151",
}


def test_each_frozen_text_is_still_the_frozen_one() -> None:
    changed = [f for f, h in FROZEN.items() if hashlib.sha256((REPO / f).read_bytes()).hexdigest() != h]
    assert not changed, f"frozen texts that changed, so their exemption no longer applies: {changed}"


def test_github_markdown_types_no_formula_as_prose() -> None:
    bad = []
    for f in _markdown():
        if f.startswith(HF_RENDERED):
            continue
        if f in FROZEN and hashlib.sha256((REPO / f).read_bytes()).hexdigest() == FROZEN[f]:
            continue
        bad += [f"{f}:{hit}" for hit in _prose_formulas((REPO / f).read_text(errors="replace"))]
    assert not bad, ("formulas typed as prose; write them in the house form $`...`$ (or quote the source "
                     "they come from):\n  " + "\n  ".join(bad[:30]))


def test_hugging_face_cards_carry_no_github_math() -> None:
    bad = [f for f in _markdown() if f.startswith(HF_RENDERED)
           and "$`" in (REPO / f).read_text(errors="replace")]
    assert not bad, f"GitHub-only $`...`$ math in Markdown that Hugging Face renders: {bad}"


def test_markdown_carries_no_special_symbols() -> None:
    found: dict[tuple[str, str], int] = {}
    for f in _markdown():
        for ch in (REPO / f).read_text(errors="replace"):
            if ord(ch) > 127:
                found[(f, ch)] = found.get((f, ch), 0) + 1
    bad = {k: v for k, v in found.items() if k not in ALLOWED_NON_ASCII}
    assert not bad, (
        "non-ASCII characters in tracked Markdown, which the user asked to avoid:\n  "
        + "\n  ".join(f"{f}: {ch!r} (U+{ord(ch):04X}) x{n}" for (f, ch), n in sorted(bad.items())))
    stale = [k for k in ALLOWED_NON_ASCII if k not in found]
    assert not stale, f"allowed cases that no longer occur; remove them from ALLOWED_NON_ASCII: {stale}"


def test_no_math_span_holds_a_control_character() -> None:
    # A backslash command written through a Python string without an r prefix loses its backslash to an escape:
    # "\times" became a TAB and "imes", "\tau_0" a TAB and "au_0". Both reached main (threat-model.md, from the
    # aggregation write-up of 2026-11-13, and models-and-benchmarks.md) and rendered as a gap and a stray word, because
    # nothing looked inside a math span for a character no formula contains. Found and repaired on 2026-11-13.
    bad = []
    for f in _markdown():
        for n, line in enumerate((REPO / f).read_text(errors="replace").splitlines(), 1):
            for span in _MATH_SPAN.findall(line):
                if any(ord(ch) < 32 for ch in span):
                    bad.append(f"{f}:{n}: {span!r}")
    assert not bad, "math spans holding a control character (a lost backslash escape?):\n  " + "\n  ".join(bad)
