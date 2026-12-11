"""The MCP channel verifies a signature with the sender's algorithm, never with the name the envelope carries (Round 86).

WHY THIS EXISTS (2026-12-01)

The fifth research pass found liboqs advisory GHSA-454p-339c-wp9p (published 2026-11-25, high): an out-of-bounds read
in CROSS signature verification. Its fix (liboqs#2555, 2026-09-09) is 34 commits after the 0.16.0 tag, CROSS is on by
default in 0.16.0's `.CMake/alg_support.cmake`, and `docker/Dockerfile.api` builds 0.16.0 with the defaults, so the API
image compiles the vulnerable verifier; GHSA-4v62-6gqr-8xw7 (SLH-DSA, medium) is the same case. The channel's
`_unwrap` took the algorithm from the envelope's `alg`. Only a holder of the channel key could write that field, and a
public key of ML-DSA's length is refused for any CROSS parameter set before liboqs runs, so no path reached it; still,
naming the scheme in the message is the algorithm-confusion pattern. The algorithm is now the sender's own.
liboqs 0.17.0 (2026-12-09) fixes both advisories, and the image builds it from 2026-12-11; the test stays, because the
pattern, not the advisory, is what it guards.

WHAT IS ASSERTED, without liboqs (verify is replaced by a recorder)

- An envelope naming another algorithm is not authenticated, and verify is never called with that name.
- An envelope naming the sender's algorithm is verified with that algorithm and the sender's public key.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("oqs")
from qsh.pqc import mcp_bridge  # noqa: E402

SENDER_ALG = "ML-DSA-65"
PUBLIC = b"\x01" * 1952


def _envelope(alg: str) -> bytes:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "t"}})
    return json.dumps({"body": body, "sig": "00" * 16, "alg": alg}).encode()


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    seen: list[tuple] = []

    def recorder(message: bytes, signature: bytes, public_key: bytes, sig_name: str) -> bool:
        seen.append((sig_name, public_key))
        return True

    monkeypatch.setattr(mcp_bridge, "verify", recorder)
    return seen


@pytest.mark.parametrize("alg", ["cross-rsdp-128-balanced", "SLH_DSA_PURE_SHA2_128S", "ML-DSA-87", "", "ml-dsa-65"])
def test_an_envelope_naming_another_algorithm_is_not_authenticated(calls: list[tuple], alg: str) -> None:
    message, authentic = mcp_bridge._unwrap(_envelope(alg), PUBLIC, SENDER_ALG)
    assert authentic is False
    assert message["method"] == "tools/call"
    assert calls == [], "verify must not run under a name the envelope chose"


def test_an_envelope_naming_the_senders_algorithm_is_verified_with_it(calls: list[tuple]) -> None:
    _, authentic = mcp_bridge._unwrap(_envelope(SENDER_ALG), PUBLIC, SENDER_ALG)
    assert authentic is True
    assert calls == [(SENDER_ALG, PUBLIC)]


def test_an_envelope_without_a_name_is_not_authenticated(calls: list[tuple]) -> None:
    raw = json.dumps({"body": json.dumps({"jsonrpc": "2.0", "id": 1, "method": "m"}), "sig": "00"}).encode()
    _, authentic = mcp_bridge._unwrap(raw, PUBLIC, SENDER_ALG)
    assert authentic is False and calls == []
