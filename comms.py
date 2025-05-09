"""Lightweight tensor send/receive helpers with size logging.

Packet format (big‑endian):
    kind : 1 byte  (b"D" = delta, b"P" = permutation)
    seed : 8 bytes (uint64)
    nraw : 4 bytes (uint32)  – uncompressed payload length
    ncmp : 4 bytes (uint32)  – compressed length
    data : ncmp bytes        – zlib‑compressed blob

Only the *sender* uses the seed.  The receiver just echoes it back to
reconstruct the same random mask.
"""

from __future__ import annotations
import socket, struct, zlib
import numpy as np, torch

_HEADER = struct.Struct("!cQII")  # 1‑byte kind, 8‑byte seed, 4+4 lengths

# -----------------------------------------------------------------------------
# Serialisation helpers
# -----------------------------------------------------------------------------

def _pack(kind: bytes, seed: int, arr: np.ndarray) -> bytes:
    raw = arr.tobytes()
    cmp = zlib.compress(raw, level=1)
    hdr = _HEADER.pack(kind, seed, len(raw), len(cmp))
    print(f"[send] raw {len(raw):>7} → cmp {len(cmp):>7} bytes")
    return hdr + cmp


def _unpack(buf: bytes) -> tuple[str, int, np.ndarray]:
    kind, seed, nraw, ncmp = _HEADER.unpack_from(buf)
    raw = zlib.decompress(buf[_HEADER.size: _HEADER.size + ncmp], bufsize=nraw)
    arr = np.frombuffer(raw, dtype=np.float32)  # dtype agreed out‑of‑band
    return kind.decode(), seed, arr

# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------

def send_tensor(sock: socket.socket, seed: int, tensor: torch.Tensor, kind: bytes = b"D") -> None:
    """Blocking send of a tensor + seed over a connected socket."""
    arr = tensor.detach().cpu().contiguous().numpy()
    pkt = _pack(kind, seed, arr)
    sock.sendall(pkt)


def recv_tensor(sock: socket.socket) -> tuple[int, torch.Tensor, str]:
    """Blocking receive; returns (seed, tensor, kind)."""
    hdr = sock.recv(_HEADER.size)
    if not hdr:
        raise ConnectionError("socket closed")
    kind, seed, nraw, ncmp = _HEADER.unpack(hdr)
    data = bytearray()
    while len(data) < ncmp:
        chunk = sock.recv(ncmp - len(data))
        if not chunk:
            raise ConnectionError("socket closed mid‑packet")
        data.extend(chunk)
    raw = zlib.decompress(data)
    if len(raw) != nraw:
        raise ValueError("decompress size mismatch")
    tensor = torch.frombuffer(raw, dtype=torch.float32).clone()
    return seed, tensor, kind.decode()