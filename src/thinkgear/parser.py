"""ThinkGear serial-stream parser and encoder.

Written from the public NeuroSky "ThinkGear Serial Stream Guide"
(copy: https://cdn.hackaday.io/files/11146476870464/ThinkGearSerialStreamGuide.pdf).
No vendor binary (Macrotellect BrainLinkParser .pyd/.so) is used or copied.

Packet layout (guide, "ThinkGear Packets")::

    [SYNC 0xAA] [SYNC 0xAA] [PLENGTH 0..169] [PAYLOAD x PLENGTH] [CHKSUM]

* CHKSUM = bitwise inverse of the lowest 8 bits of the sum of the payload bytes.
* PLENGTH == 0xAA (170) is another SYNC byte (guide, parsing step 3); PLENGTH
  > 169 is otherwise invalid. (The guide's step 3 says "greater than 170" while
  its header section and sample C code reject > 169; both rules agree once
  170 is treated as SYNC.)
* Payload = sequence of DataRows: ``[EXCODE 0x55]* [CODE] [VLENGTH if CODE >= 0x80] [VALUE]``.
  The number of leading 0x55 bytes is the Extended Code Level.

Decoded codes (Extended Code Level 0, guide "Data Values" table):

    0x02 POOR_SIGNAL  1 byte, 0..255 (any non-zero = noise; 200 = electrodes off skin)
    0x03 HEART_RATE   1 byte, 0..255
    0x04 ATTENTION    1 byte, 0..100 (proprietary eSense)
    0x05 MEDITATION   1 byte, 0..100 (proprietary eSense)
    0x06 RAW_8BIT     1 byte, 0..255
    0x07 RAW_MARKER   1 byte, always 0
    0x80 RAW          2 bytes, signed int16 big-endian (ASIC ~ -2048..2047, ~512 Hz)
    0x81 EEG_POWER    32 bytes, 8 x big-endian IEEE-754 float32 (legacy)
    0x83 ASIC_EEG_POWER 24 bytes, 8 x unsigned 24-bit big-endian, band order
                      delta, theta, low_alpha, high_alpha, low_beta, high_beta,
                      low_gamma, mid_gamma (~1 Hz, unitless)
    0x86 RRINTERVAL   2 bytes, unsigned big-endian, milliseconds

Everything else (including all codes at Extended Code Level >= 1 and the
undocumented extended packets emitted by Macrotellect firmware) is counted in
``ThinkGearParser.stats.unknown_codes`` and skipped; it never raises.

The parser is buffer-based and tolerant: a packet may be split across any
number of ``feed()`` calls, and after a checksum error the scan restarts one
byte after the rejected SYNC pair, so a real packet whose header was swallowed
by a truncated packet is still recovered.
"""

from __future__ import annotations

import struct
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

SYNC = 0xAA
EXCODE = 0x55
MAX_PLENGTH = 169

CODE_POOR_SIGNAL = 0x02
CODE_HEART_RATE = 0x03
CODE_ATTENTION = 0x04
CODE_MEDITATION = 0x05
CODE_RAW_8BIT = 0x06
CODE_RAW_MARKER = 0x07
CODE_RAW = 0x80
CODE_EEG_POWER = 0x81
CODE_ASIC_EEG_POWER = 0x83
CODE_RR_INTERVAL = 0x86

ASIC_BAND_NAMES: Tuple[str, ...] = (
    "delta",
    "theta",
    "low_alpha",
    "high_alpha",
    "low_beta",
    "high_beta",
    "low_gamma",
    "mid_gamma",
)

# Band edges in Hz as stated in the guide (section on ASIC_EEG_POWER).
ASIC_BAND_EDGES_HZ: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 2.75),
    "theta": (3.5, 6.75),
    "low_alpha": (7.5, 9.25),
    "high_alpha": (10.0, 11.75),
    "low_beta": (13.0, 16.75),
    "high_beta": (18.0, 29.75),
    "low_gamma": (31.0, 39.75),
    "mid_gamma": (41.0, 49.75),
}

UINT24_MAX = 0xFFFFFF


def _decode_u8(value: bytes) -> int:
    return value[0]


def _decode_raw(value: bytes) -> int:
    return struct.unpack(">h", value)[0]


def _decode_u16(value: bytes) -> int:
    return struct.unpack(">H", value)[0]


def _decode_asic(value: bytes) -> Dict[str, int]:
    return {
        name: (value[3 * i] << 16) | (value[3 * i + 1] << 8) | value[3 * i + 2]
        for i, name in enumerate(ASIC_BAND_NAMES)
    }


def _decode_eeg_power(value: bytes) -> Dict[str, float]:
    floats = struct.unpack(">8f", value)
    return dict(zip(ASIC_BAND_NAMES, floats))


# code -> (name, expected value length, decoder)
_DECODERS: Dict[int, Tuple[str, int, Any]] = {
    CODE_POOR_SIGNAL: ("poor_signal", 1, _decode_u8),
    CODE_HEART_RATE: ("heart_rate", 1, _decode_u8),
    CODE_ATTENTION: ("attention", 1, _decode_u8),
    CODE_MEDITATION: ("meditation", 1, _decode_u8),
    CODE_RAW_8BIT: ("raw_8bit", 1, _decode_u8),
    CODE_RAW_MARKER: ("raw_marker", 1, _decode_u8),
    CODE_RAW: ("raw", 2, _decode_raw),
    CODE_EEG_POWER: ("eeg_power", 32, _decode_eeg_power),
    CODE_ASIC_EEG_POWER: ("asic_eeg_power", 24, _decode_asic),
    CODE_RR_INTERVAL: ("rr_interval_ms", 2, _decode_u16),
}


@dataclass(frozen=True)
class DataRow:
    """One DataRow of a ThinkGear payload.

    ``name`` is ``None`` and ``value`` is the raw ``bytes`` for unknown codes.
    """

    excode_level: int
    code: int
    name: Optional[str]
    value: Any
    raw_value: bytes


@dataclass(frozen=True)
class Packet:
    """A checksum-valid ThinkGear packet."""

    rows: Tuple[DataRow, ...]
    payload: bytes

    def values(self) -> Dict[str, Any]:
        """Decoded known rows as ``{name: value}`` (last row wins on duplicates)."""
        return {row.name: row.value for row in self.rows if row.name is not None}

    @property
    def is_raw_only(self) -> bool:
        """True if every row is a 0x80 RAW sample (the 512 Hz packets)."""
        return bool(self.rows) and all(
            row.excode_level == 0 and row.code == CODE_RAW for row in self.rows
        )


@dataclass
class ParserStats:
    """Running counters; never reset by the parser itself."""

    bytes_in: int = 0
    packets_ok: int = 0
    checksum_errors: int = 0
    plength_errors: int = 0
    malformed_payloads: int = 0
    bad_value_lengths: int = 0
    bytes_discarded: int = 0
    unknown_codes: Counter = field(default_factory=Counter)

    @property
    def checksum_valid_fraction(self) -> Optional[float]:
        total = self.packets_ok + self.checksum_errors
        return None if total == 0 else self.packets_ok / total

    def as_dict(self) -> Dict[str, Any]:
        return {
            "bytes_in": self.bytes_in,
            "packets_ok": self.packets_ok,
            "checksum_errors": self.checksum_errors,
            "plength_errors": self.plength_errors,
            "malformed_payloads": self.malformed_payloads,
            "bad_value_lengths": self.bad_value_lengths,
            "bytes_discarded": self.bytes_discarded,
            "unknown_codes": {
                f"excode{level}:0x{code:02X}": count
                for (level, code), count in sorted(self.unknown_codes.items())
            },
            "checksum_valid_fraction": self.checksum_valid_fraction,
        }


def checksum(payload: bytes) -> int:
    """Guide: inverse of the lowest 8 bits of the payload byte sum."""
    return (~sum(payload)) & 0xFF


def parse_payload(payload: bytes, stats: Optional[ParserStats] = None) -> Tuple[DataRow, ...]:
    """Splits a payload into DataRows. Never raises on malformed input.

    A row that runs past the end of the payload stops parsing (rows decoded so
    far are kept) and increments ``malformed_payloads``.
    """
    stats = stats if stats is not None else ParserStats()
    rows: List[DataRow] = []
    i = 0
    n = len(payload)
    while i < n:
        level = 0
        while i < n and payload[i] == EXCODE:
            level += 1
            i += 1
        if i >= n:
            stats.malformed_payloads += 1
            break
        code = payload[i]
        i += 1
        if code >= 0x80:
            if i >= n:
                stats.malformed_payloads += 1
                break
            vlen = payload[i]
            i += 1
        else:
            vlen = 1
        if i + vlen > n:
            stats.malformed_payloads += 1
            break
        value = bytes(payload[i : i + vlen])
        i += vlen

        decoder = _DECODERS.get(code) if level == 0 else None
        if decoder is None:
            stats.unknown_codes[(level, code)] += 1
            rows.append(DataRow(level, code, None, value, value))
            continue
        name, expected_len, fn = decoder
        if vlen != expected_len:
            stats.bad_value_lengths += 1
            stats.unknown_codes[(level, code)] += 1
            rows.append(DataRow(level, code, None, value, value))
            continue
        rows.append(DataRow(level, code, name, fn(value), value))
    return tuple(rows)


class ThinkGearParser:
    """Incremental, tolerant ThinkGear stream parser.

    Usage::

        parser = ThinkGearParser()
        for chunk in byte_source:
            for packet in parser.feed(chunk):
                ...
        parser.stats.as_dict()
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self.stats = ParserStats()

    def reset(self) -> None:
        """Drops buffered partial data (call after a reconnection)."""
        self.stats.bytes_discarded += len(self._buf)
        self._buf.clear()

    def feed(self, data: Union[bytes, bytearray, memoryview]) -> List[Packet]:
        """Consumes bytes and returns every complete, checksum-valid packet."""
        if not data:
            return []
        self.stats.bytes_in += len(data)
        self._buf.extend(data)
        buf = self._buf
        packets: List[Packet] = []
        pos = 0
        n = len(buf)
        while True:
            start = buf.find(b"\xaa\xaa", pos)
            if start < 0:
                # Keep a trailing 0xAA: it may be the first SYNC of the next packet.
                keep_from = n - 1 if n > pos and buf[n - 1] == SYNC else n
                self.stats.bytes_discarded += keep_from - pos
                pos = keep_from
                break
            self.stats.bytes_discarded += start - pos
            j = start + 2
            while j < n and buf[j] == SYNC:  # PLENGTH == 170 -> still SYNC
                j += 1
            if j >= n:
                # Need PLENGTH. Bound memory on a pathological run of 0xAA bytes.
                pos = start if n - start <= 4096 else n - 2
                self.stats.bytes_discarded += pos - start
                break
            plength = buf[j]
            if plength > MAX_PLENGTH:
                self.stats.plength_errors += 1
                self.stats.bytes_discarded += 1
                pos = start + 1
                continue
            end = j + 1 + plength  # index of CHKSUM
            if end >= n:
                pos = start
                break  # need the rest of the packet
            payload = bytes(buf[j + 1 : end])
            if checksum(payload) != buf[end]:
                self.stats.checksum_errors += 1
                self.stats.bytes_discarded += 1
                pos = start + 1  # rescan inside the rejected bytes
                continue
            rows = parse_payload(payload, self.stats)
            packets.append(Packet(rows=rows, payload=payload))
            self.stats.packets_ok += 1
            pos = end + 1
        del buf[:pos]
        return packets


# ---------------------------------------------------------------------------
# Encoder (used by the replay and synthetic sources and by the tests)
# ---------------------------------------------------------------------------


def encode_row(code: int, value: bytes, excode_level: int = 0) -> bytes:
    """Encodes one DataRow. Codes >= 0x80 get a VLENGTH byte."""
    if not 0 <= code <= 0xFF or code in (EXCODE, SYNC):
        raise ValueError(f"invalid code 0x{code:02X}")
    value = bytes(value)
    head = bytes([EXCODE] * excode_level) + bytes([code])
    if code >= 0x80:
        if len(value) > 0xFF:
            raise ValueError("value too long")
        return head + bytes([len(value)]) + value
    if len(value) != 1:
        raise ValueError(f"single-byte code 0x{code:02X} needs exactly one value byte")
    return head + value


def row_poor_signal(value: int) -> bytes:
    return encode_row(CODE_POOR_SIGNAL, bytes([_clamp(value, 0, 255)]))


def row_attention(value: int) -> bytes:
    return encode_row(CODE_ATTENTION, bytes([_clamp(value, 0, 100)]))


def row_meditation(value: int) -> bytes:
    return encode_row(CODE_MEDITATION, bytes([_clamp(value, 0, 100)]))


def row_raw(value: int) -> bytes:
    return encode_row(CODE_RAW, struct.pack(">h", _clamp(value, -32768, 32767)))


def row_rr_interval(value_ms: int) -> bytes:
    return encode_row(CODE_RR_INTERVAL, struct.pack(">H", _clamp(value_ms, 0, 0xFFFF)))


def row_asic(bands: Union[Sequence[int], Dict[str, int]]) -> bytes:
    """Encodes 0x83 from 8 values (sequence in guide order, or dict by name).

    Values are clamped to the unsigned 24-bit range.
    """
    if isinstance(bands, dict):
        values = [bands[name] for name in ASIC_BAND_NAMES]
    else:
        values = list(bands)
    if len(values) != 8:
        raise ValueError("ASIC_EEG_POWER needs exactly 8 band values")
    out = bytearray()
    for v in values:
        v = _clamp(int(v), 0, UINT24_MAX)
        out += bytes([(v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF])
    return encode_row(CODE_ASIC_EEG_POWER, bytes(out))


def encode_packet(rows: Union[bytes, Iterable[bytes]]) -> bytes:
    """Builds a full packet ``AA AA PLENGTH PAYLOAD CHKSUM``.

    ``rows`` is either an already-encoded payload (``bytes``) or an iterable
    of encoded rows (see ``row_*`` helpers / ``encode_row``).
    """
    payload = bytes(rows) if isinstance(rows, (bytes, bytearray)) else b"".join(rows)
    if len(payload) > MAX_PLENGTH:
        raise ValueError(f"payload length {len(payload)} exceeds {MAX_PLENGTH}")
    return bytes([SYNC, SYNC, len(payload)]) + payload + bytes([checksum(payload)])


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))
