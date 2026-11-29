"""The CTD5G check's pcap reader on a capture built here (Round 86, batch 14): pcap records, Ethernet and IPv4/UDP,
CTD5G's marker packets, the PFCP header and its top-level IEs, and the non-UDP or truncated frames it must skip."""

from __future__ import annotations

import importlib.util
import io
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pcap_lite", REPO / "scripts" / "pcap_lite.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def _ip(src: str, dst: str, proto: int, body: bytes) -> bytes:
    ver_ihl, total = 0x45, 20 + len(body)
    head = struct.pack("!BBHHHBBH4s4s", ver_ihl, 0, total, 0, 0, 64, proto, 0,
                       bytes(map(int, src.split("."))), bytes(map(int, dst.split("."))))
    return head + body


def _udp(sport: int, dport: int, payload: bytes) -> bytes:
    return struct.pack("!HHHH", sport, dport, 8 + len(payload), 0) + payload


def _eth(ip: bytes, ethertype: int = 0x0800) -> bytes:
    return b"\x00" * 12 + struct.pack("!H", ethertype) + ip


def _pcap(frames: list[tuple[float, bytes]], nano: bool = False) -> bytes:
    magic = 0xA1B23C4D if nano else 0xA1B2C3D4
    out = struct.pack("<IHHiIII", magic, 2, 4, 0, 0, 65535, P.LINK_ETHERNET)
    for ts, f in frames:
        sec = int(ts)
        frac = round((ts - sec) * (1e9 if nano else 1e6))
        out += struct.pack("<IIII", sec, frac, len(f), len(f)) + f
    return out


def _pfcp_with_seid(mtype: int, ies: list[tuple[int, bytes]]) -> bytes:
    body = b"".join(struct.pack("!HH", t, len(v)) + v for t, v in ies)
    rest = struct.pack("!Q", 0x1234) + b"\x00\x00\x07\x00" + body          # SEID, then sequence and priority/spare
    return bytes([0x21, mtype]) + struct.pack("!H", len(rest)) + rest      # version 1, S set


def test_the_reader_finds_markers_pfcp_and_skips_the_rest() -> None:
    marker = struct.pack("!i", 42) + bytes([0b11000000]) + b"flood_etablishment".ljust(20, b"\x00")
    frames = [
        (1.5, _eth(_ip("10.100.200.1", "10.100.200.2", 17, _udp(9999, 9999, marker)))),
        (1.75, _eth(_ip("10.100.200.66", "10.100.200.2", 17, _udp(8805, 8805, _pfcp_with_seid(50, [(60, b"\x01\x02"), (57, b"")]))))),
        (2.0, _eth(_ip("10.100.200.8", "10.100.200.2", 6, b"\x00" * 20))),          # TCP: no UDP layer
        (2.5, _eth(b"\x00" * 10, ethertype=0x86DD)),                                   # not IPv4
    ]
    got = list(P.packets(io.BytesIO(_pcap(frames))))
    assert [round(t, 6) for t, _, _ in got] == [1.5, 1.75, 2.0, 2.5]
    u0 = P.udp(got[0][1], got[0][2])
    m = P.marker(u0)
    assert m == P.Marker(42, 1, 1, "flood_etablishment") and P.pfcp(u0) is None
    u1 = P.udp(got[1][1], got[1][2])
    assert (u1.src, u1.dst, u1.sport, u1.dport) == ("10.100.200.66", "10.100.200.2", 8805, 8805)
    pf = P.pfcp(u1)
    assert pf.msg_type == 50 and pf.s == 1 and pf.version == 1 and pf.ie_types == (60, 57) and P.marker(u1) is None
    assert P.udp(got[2][1], got[2][2]) is None and P.udp(got[3][1], got[3][2]) is None


def test_nanosecond_and_truncated_streams() -> None:
    frame = _eth(_ip("1.2.3.4", "5.6.7.8", 17, _udp(1, 2, b"x")))
    got = list(P.packets(io.BytesIO(_pcap([(3.000000001, frame)], nano=True))))
    assert len(got) == 1 and abs(got[0][0] - 3.000000001) < 1e-9
    whole = _pcap([(1.0, frame), (2.0, frame)])
    assert len(list(P.packets(io.BytesIO(whole[:-3])))) == 1                    # a cut last record is not yielded


def test_the_header_flags_sit_where_ts_29_244_puts_them() -> None:
    """Octet 1 of the PFCP header (TS 29.244 7.2.2.1): version in bits 8-6, FO in bit 3 (0x04), MP in bit 2 (0x02) and
    S in bit 1 (0x01). The CTD5G structure addendum names the MP flag as the one the attacker's requests lack, so the
    reader must not swap MP and FO."""
    body = _pfcp_with_seid(54, [])
    for octet, (fo, mp, s) in ((0x21, (0, 0, 1)), (0x23, (0, 1, 1)), (0x25, (1, 0, 1)), (0x27, (1, 1, 1))):
        u = P.Udp("10.0.0.1", "10.0.0.2", 8805, 8805, bytes([octet]) + body[1:])
        pf = P.pfcp(u)
        assert (pf.version, pf.fo, pf.mp, pf.s) == (1, fo, mp, s), hex(octet)
