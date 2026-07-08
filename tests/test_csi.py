"""Wire-format round-trip tests. Run: .venv/bin/python tests/test_csi.py

The v2 layout here mirrors firmware/csi-frame-v2.patch byte-for-byte; if one
side changes, this test is the tripwire.
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from csi import CSI_MAGIC, CSI_MAGIC_V2, parse_udp_frame  # noqa: E402

IQ = bytes(range(128))  # 64 subcarriers


def v2_datagram() -> bytes:
    hdr = struct.pack("<IBBHIIbb", CSI_MAGIC_V2, 7, 1, 64, 2437, 42, -55, -92)
    hdr += bytes([0, 0x20])                # ppdu_type, flags (bit5 = MAC filter)
    hdr += bytes([6, 0])                   # channel, reserved
    hdr += bytes.fromhex("a4cf12345678")   # TX MAC
    assert len(hdr) == 28
    return hdr + IQ


def test_v2():
    node, rssi, iq, extra = parse_udp_frame(v2_datagram())
    assert (node, rssi) == (7, -55)
    assert extra == {"tx_mac": "a4:cf:12:34:56:78", "channel": 6}
    assert len(iq) == 64 and iq.dtype == np.complex64


def test_v1():
    hdr = struct.pack("<IBBHIIbb", CSI_MAGIC, 3, 1, 64, 2412, 1, -60, -90) + bytes(2)
    node, rssi, iq, extra = parse_udp_frame(hdr + IQ)
    assert (node, rssi, extra) == (3, -60, {}) and len(iq) == 64


def test_rejects():
    assert parse_udp_frame(b"\x00" * 40) is None
    assert parse_udp_frame(v2_datagram()[:-68]) is None  # truncated payload


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: OK")
