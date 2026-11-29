"""Tests for the ThinkGear packet parser / encoder (src/thinkgear/parser.py)."""

import random
import struct

import pytest

from src.thinkgear.parser import (
    ASIC_BAND_NAMES,
    MAX_PLENGTH,
    ThinkGearParser,
    checksum,
    encode_packet,
    encode_row,
    row_asic,
    row_attention,
    row_meditation,
    row_poor_signal,
    row_raw,
    row_rr_interval,
)


def test_guide_example_packet_checksum_and_values():
    # Example from the ThinkGear Serial Stream Guide:
    # AA AA 08 02 20 01 7E 04 12 05 60 E3
    data = bytes.fromhex("AAAA08022001 7E04120560E3".replace(" ", ""))
    parser = ThinkGearParser()
    packets = parser.feed(data)
    assert len(packets) == 1
    values = packets[0].values()
    assert values["poor_signal"] == 0x20
    assert values["attention"] == 0x12
    assert values["meditation"] == 0x60
    # 0x01 (battery) is not in the guide's code table -> counted as unknown
    assert parser.stats.unknown_codes[(0, 0x01)] == 1
    assert checksum(bytes.fromhex("022001 7E04120560".replace(" ", ""))) == 0xE3


def test_round_trip_all_decoded_codes():
    bands = {name: (i + 1) * 100_003 for i, name in enumerate(ASIC_BAND_NAMES)}
    packet = encode_packet(
        [
            row_poor_signal(200),
            row_asic(bands),
            row_attention(55),
            row_meditation(42),
            row_rr_interval(812),
            encode_row(0x03, bytes([71])),
        ]
    )
    raw_packets = b"".join(encode_packet(row_raw(v)) for v in (-2048, -1, 0, 1, 2047, -32768, 32767))
    parser = ThinkGearParser()
    out = parser.feed(raw_packets + packet)
    assert [p.values()["raw"] for p in out[:-1]] == [-2048, -1, 0, 1, 2047, -32768, 32767]
    assert all(p.is_raw_only for p in out[:-1])
    values = out[-1].values()
    assert values["poor_signal"] == 200
    assert values["asic_eeg_power"] == bands
    assert values["attention"] == 55
    assert values["meditation"] == 42
    assert values["rr_interval_ms"] == 812
    assert values["heart_rate"] == 71
    assert parser.stats.checksum_errors == 0
    assert parser.stats.checksum_valid_fraction == 1.0


def test_raw_is_big_endian_twos_complement():
    payload = bytes([0x80, 0x02, 0xFF, 0x38])  # 0xFF38 = -200
    packets = ThinkGearParser().feed(encode_packet(payload))
    assert packets[0].values()["raw"] == struct.unpack(">h", b"\xff\x38")[0] == -200


def test_asic_uint24_big_endian_order():
    value = bytes(range(1, 25))
    packets = ThinkGearParser().feed(encode_packet(encode_row(0x83, value)))
    bands = packets[0].values()["asic_eeg_power"]
    assert bands["delta"] == (1 << 16) | (2 << 8) | 3
    assert bands["mid_gamma"] == (22 << 16) | (23 << 8) | 24
    assert list(bands) == list(ASIC_BAND_NAMES)


def test_invalid_checksum_is_rejected_and_parser_recovers():
    good = encode_packet(row_raw(123))
    bad = bytearray(encode_packet(row_raw(456)))
    bad[-1] ^= 0xFF
    parser = ThinkGearParser()
    packets = parser.feed(bytes(bad) + good)
    assert [p.values()["raw"] for p in packets] == [123]
    assert parser.stats.checksum_errors == 1


def test_truncated_packet_followed_by_valid_packet_is_recovered():
    # First packet loses its last 3 bytes (Bluetooth drop); its PLENGTH then
    # swallows the start of the next packet, which must still be found.
    first = encode_packet([row_poor_signal(0), row_asic([1000] * 8)])[:-3]
    second = encode_packet(row_raw(-77))
    third = encode_packet(row_raw(88))
    parser = ThinkGearParser()
    packets = parser.feed(first + second + third + encode_packet(row_raw(5)) * 10)
    raws = [p.values().get("raw") for p in packets]
    assert -77 in raws and 88 in raws
    assert parser.stats.checksum_errors >= 1


def test_plength_too_large_is_skipped():
    data = bytes([0xAA, 0xAA, MAX_PLENGTH + 2]) + bytes(10) + encode_packet(row_raw(9))
    parser = ThinkGearParser()
    packets = parser.feed(data)
    assert [p.values()["raw"] for p in packets] == [9]
    assert parser.stats.plength_errors == 1


def test_plength_170_is_treated_as_extra_sync():
    data = bytes([0xAA]) + encode_packet(row_raw(31))  # AA AA AA 04 ...
    packets = ThinkGearParser().feed(data)
    assert [p.values()["raw"] for p in packets] == [31]


def test_max_plength_round_trip_and_encoder_limit():
    payload = bytes([0x02, 0x00]) * (MAX_PLENGTH // 2) + bytes([0x07, 0x00])[: MAX_PLENGTH % 2]
    assert len(payload) <= MAX_PLENGTH
    assert len(ThinkGearParser().feed(encode_packet(payload))) == 1
    with pytest.raises(ValueError):
        encode_packet(bytes(MAX_PLENGTH + 1))


def test_excode_and_unknown_codes_are_counted_and_skipped():
    payload = (
        encode_row(0x10, bytes([1]), excode_level=1)  # extended level 1, single byte
        + encode_row(0x90, bytes([1, 2, 3, 4, 5]), excode_level=2)  # level 2, multi-byte
        + encode_row(0xB0, bytes(7))  # undocumented multi-byte code at level 0
        + row_poor_signal(26)
    )
    parser = ThinkGearParser()
    packets = parser.feed(encode_packet(payload))
    assert packets[0].values() == {"poor_signal": 26}
    assert parser.stats.unknown_codes[(1, 0x10)] == 1
    assert parser.stats.unknown_codes[(2, 0x90)] == 1
    assert parser.stats.unknown_codes[(0, 0xB0)] == 1
    assert parser.stats.as_dict()["unknown_codes"]["excode2:0x90"] == 1


def test_known_code_with_wrong_length_is_not_decoded():
    packets = ThinkGearParser().feed(encode_packet(encode_row(0x80, bytes([1, 2, 3]))))
    assert packets[0].values() == {}


def test_malformed_payload_row_running_past_end():
    payload = bytes([0x02, 0x00, 0x83, 0x18, 0x01])  # 0x83 announces 24 bytes, has 1
    parser = ThinkGearParser()
    packets = parser.feed(encode_packet(payload))
    assert packets[0].values() == {"poor_signal": 0}
    assert parser.stats.malformed_payloads == 1


def test_packet_split_across_reads_byte_by_byte():
    stream = b"".join(encode_packet(row_raw(v)) for v in range(-50, 50)) + encode_packet(
        [row_poor_signal(0), row_asic([7] * 8)]
    )
    parser = ThinkGearParser()
    packets = []
    for i in range(len(stream)):
        packets.extend(parser.feed(stream[i : i + 1]))
    assert len(packets) == 101
    assert [p.values()["raw"] for p in packets[:100]] == list(range(-50, 50))
    assert parser.stats.bytes_discarded == 0


def test_raw_value_bytes_equal_to_sync_do_not_break_framing():
    stream = b"".join(encode_packet(row_raw(v)) for v in (-21846, 0x00AA, -86)) * 3  # 0xAAAA, 0x00AA, 0xFFAA
    packets = ThinkGearParser().feed(stream)
    assert [p.values()["raw"] for p in packets] == [-21846, 0x00AA, -86] * 3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fuzz_random_bytes_never_raise(seed):
    rng = random.Random(seed)
    parser = ThinkGearParser()
    fed = 0
    while fed < 10_000:
        chunk = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 200)))
        parser.feed(chunk)
        fed += len(chunk)
    assert parser.stats.bytes_in == fed
    assert parser.stats.bytes_discarded >= 0
    # a valid packet after garbage is still parsed
    packets = parser.feed(bytes(200) + encode_packet(row_raw(1234)))
    assert any(p.values().get("raw") == 1234 for p in packets)


def test_fuzz_10000_bytes_biased_to_sync_and_codes():
    rng = random.Random(42)
    alphabet = [0xAA, 0x55, 0x02, 0x80, 0x83, 0x86, 0x04, 0x05, 0x00, 0xFF]
    data = bytes(rng.choice(alphabet) if rng.random() < 0.6 else rng.randrange(256) for _ in range(10_000))
    parser = ThinkGearParser()
    for i in range(0, len(data), 97):
        parser.feed(data[i : i + 97])
    stats = parser.stats.as_dict()
    assert stats["bytes_in"] == 10_000
    assert stats["bytes_discarded"] >= 0


def test_mixed_valid_stream_with_corruption_rate():
    rng = random.Random(3)
    out = bytearray()
    sent = 0
    for i in range(2000):
        pkt = bytearray(encode_packet(row_raw(rng.randrange(-2048, 2048))))
        if rng.random() < 0.02:
            pkt[rng.randrange(3, len(pkt))] ^= 0x10  # corrupt payload or checksum
        else:
            sent += 1
        out += pkt
    parser = ThinkGearParser()
    packets = parser.feed(bytes(out))
    assert len(packets) == sent
    assert parser.stats.checksum_errors == 2000 - sent
