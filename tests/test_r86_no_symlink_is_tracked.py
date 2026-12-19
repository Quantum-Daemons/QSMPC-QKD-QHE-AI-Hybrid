"""No symbolic link is tracked (Round 86, batch 46, 2026-12-19).

WHY THIS EXISTS. A worktree links `.venv` and `data-full` to the main checkout's, and `.gitignore` named both with a
trailing slash, which matches a directory and not a link. So 38ec1ddb (2026-12-17) committed both links. Locally they
resolve and every gate passed; on the CI runner `.venv` pointed at a path that does not exist there, and the Python
job's `actions/setup-python` stopped on it (ELOOP) before a test ran. A link in the tree points at this machine's
layout, not at anything the repository holds.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_no_symbolic_link_is_tracked() -> None:
    out = subprocess.run(["git", "ls-files", "-s"], cwd=REPO, check=True, capture_output=True, text=True).stdout
    links = [line.split("\t", 1)[1] for line in out.splitlines() if line.startswith("120000 ")]
    assert links == [], f"tracked symbolic links (git rm --cached them and ignore the path without a trailing slash): {links}"


def test_the_two_worktree_links_are_ignored_as_links() -> None:
    for path in (".venv", "data-full"):
        r = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=REPO, check=False)
        assert r.returncode == 0, f"{path} is not ignored as a file or link"
