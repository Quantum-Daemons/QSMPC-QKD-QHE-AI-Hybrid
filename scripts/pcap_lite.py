"""A minimal pcap reader for the CTD5G check (Round 86, batch 14): classic pcap files (microsecond or nanosecond,
either byte order), Ethernet (with one 802.1Q tag) or Linux cooked capture links, IPv4, UDP, the PFCP header and its
top-level information elements (3GPP TS 29.244, sections 7.2.2 and 8.1.1), and CTD5G's marker packets. The standard
library only: no tshark, no scapy.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from typing import BinaryIO, NamedTuple

LINK_ETHERNET, LINK_LINUX_SLL = 1, 113
MARKER_PORT, PFCP_PORT = 9999, 8805


class Udp(NamedTuple):
    src: str
    dst: str
    sport: int
    dport: int
    payload: bytes


class Pfcp(NamedTuple):
    version: int
    fo: int
    mp: int
    s: int
    msg_type: int
    length: int
    ie_types: tuple[int, ...]


class Marker(NamedTuple):
    ident: int
    start: int
    attack: int
    name: str


def packets(fh: BinaryIO) -> Iterator[tuple[float, int, bytes]]:
    """(timestamp in seconds, link type, frame bytes) for every record of a classic pcap stream."""
    head = fh.read(24)
    if len(head) < 24:
        return
    magic = struct.unpack("<I", head[:4])[0]
    if magic in (0xA1B2C3D4, 0xA1B23C4D):
        endian = "<"
    elif magic in (0xD4C3B2A1, 0x4D3CB2A1):
        endian = ">"
    else:
        raise ValueError(f"not a classic pcap stream (magic {magic:#x})")
    nano = magic in (0xA1B23C4D, 0x4D3CB2A1)
    link = struct.unpack(endian + "I", head[20:24])[0]
    scale = 1e-9 if nano else 1e-6
    while True:
        rec = fh.read(16)
        if len(rec) < 16:
            return
        sec, frac, incl, _orig = struct.unpack(endian + "IIII", rec)
        data = fh.read(incl)
        if len(data) < incl:
            return
        yield sec + frac * scale, link, data


def _ipv4(link: int, data: bytes) -> bytes | None:
    if link == LINK_ETHERNET:
        if len(data) < 14:
            return None
        et, off = struct.unpack("!H", data[12:14])[0], 14
        if et == 0x8100 and len(data) >= 18:
            et, off = struct.unpack("!H", data[16:18])[0], 18
        return data[off:] if et == 0x0800 else None
    if link == LINK_LINUX_SLL:
        if len(data) < 16 or struct.unpack("!H", data[14:16])[0] != 0x0800:
            return None
        return data[16:]
    return None


def udp(link: int, data: bytes) -> Udp | None:
    """The IPv4/UDP layer of a frame, or None for anything else (or a truncated header)."""
    ip = _ipv4(link, data)
    if ip is None or len(ip) < 20 or ip[0] >> 4 != 4 or ip[9] != 17:
        return None
    ihl = (ip[0] & 0x0F) * 4
    if len(ip) < ihl + 8:
        return None
    sport, dport = struct.unpack("!HH", ip[ihl:ihl + 4])
    return Udp(".".join(map(str, ip[12:16])), ".".join(map(str, ip[16:20])), sport, dport, ip[ihl + 8:])


def marker(u: Udp) -> Marker | None:
    """CTD5G's marker: a 4-byte identifier, one byte of flags (start, attack), 20 bytes of name, on UDP port 9999."""
    if MARKER_PORT not in (u.sport, u.dport) or len(u.payload) < 25:
        return None
    ident = struct.unpack("!i", u.payload[:4])[0]
    flags = u.payload[4]
    return Marker(ident, (flags >> 7) & 1, (flags >> 6) & 1, u.payload[5:25].rstrip(b"\x00").decode("latin-1"))


def pfcp(u: Udp) -> Pfcp | None:
    """The PFCP header and its top-level IE types, or None if the payload is not PFCP on port 8805."""
    p = u.payload
    if PFCP_PORT not in (u.sport, u.dport) or len(p) < 8:
        return None
    flags, mtype, length = p[0], p[1], struct.unpack("!H", p[2:4])[0]
    s = flags & 0x01
    body = 4 + (8 if s else 0) + 4                      # the SEID if S is set, then sequence number and priority/spare
    ies, i, end = [], body, min(len(p), 4 + length)
    while i + 4 <= end:
        t, n = struct.unpack("!HH", p[i:i + 4])
        ies.append(t)
        i += 4 + n
    return Pfcp(flags >> 5, (flags >> 2) & 1, (flags >> 1) & 1, s, mtype, length, tuple(ies))
