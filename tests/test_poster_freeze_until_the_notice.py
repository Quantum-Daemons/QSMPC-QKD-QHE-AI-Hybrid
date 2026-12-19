"""`main` kept what the FHE.org 2027 poster states until its notification (the owner's rule of 2026-11-05).

The poster, submitted with a link to this repository, stated the demo's CKKS parameters and cited eleven files for them,
so until its notification a change that moved one of those numbers would have made the submitted poster wrong about the
repository it links to. The notification came on 2026-12-18 and the freeze was lifted on 2026-12-19 (Round 86, batch
46; the register's `BLOCKED UNTIL 2026-12-19` line is stamped executed): the checks that held the cited files, the CKKS
parameters and `web/src/lib/clientFHE.ts`'s bytes are gone, and `clientFHE.ts` may change again. What stays is the
record of the node-seal move the owner chose before the notice, and the development guide's line for a reader who
follows the poster's link.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: The poster names node-seal 7.0.0 (SEAL 4.1.2). On 2026-12-06 the owner chose to move to 7.1.0 (SEAL 4.7.3) before the
#: notice, with keeping 7.0.0 until 2026-12-19 offered beside it; the lock moved in Round 86's batch 36. So this checks the
#: move happened as chosen and that the development guide tells a reader who follows the poster's link what it named.
def test_the_node_seal_release_the_poster_names_and_its_move() -> None:
    lock = json.loads((REPO / "web" / "package-lock.json").read_text())
    assert lock["packages"]["node_modules/node-seal"]["version"] == "7.1.0"
    dev = (REPO / "docs" / "development.md").read_text()
    assert "The FHE.org 2027 poster, submitted with a link to this repository, names node-seal 7.0.0" in dev
