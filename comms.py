import struct, socket, torch
import zstandard as zstd


# ---------------------------------------------------------------------
# Packet header: kind | seed | nraw | ncmp  (big-endian)
_HEADER = struct.Struct('!cQII')

def send_tensor(sock: socket.socket,
                seed: int,
                tensor: torch.Tensor,
                kind: bytes = b'D',
                level: int = 1) -> int:
    """
    kind b'D'  – delta activations (float16)
         b'P'  – permutation vector  (uint32)
    """
    raw = tensor.cpu().numpy().tobytes()
    cmp = zstd.ZstdCompressor(level=3).compress(raw)
    header = _HEADER.pack(kind, seed, len(raw), len(cmp))
    sock.sendall(header + cmp)
    print(f"[send] raw {len(raw):7d} → cmp {len(cmp):7d} bytes")
    return len(cmp)

def send_qtensor(sock: socket.socket,
                 seed: int,
                 scale: float,
                 qvals: torch.Tensor,
                 kind: bytes = b'Q') -> int:   # ← add parameter with default

    """
    Quantised tensor codec (kind b'Q').

    Payload  = 4-byte little-endian float32 `scale`
             + int8 values (same shape as original delta, row-major).
    Receiver reconstructs:  delta = qvals.float() * scale
    """
    assert qvals.dtype == torch.int8 and qvals.is_contiguous()
    raw = struct.pack('<f', scale) + qvals.cpu().numpy().tobytes()

    cmp = zstd.ZstdCompressor(level=3).compress(raw)

    nraw, ncmp = len(raw), len(cmp)
    header = _HEADER.pack(kind, seed, nraw, ncmp)
    sock.sendall(header + cmp)
    print(f"[send Q] raw {nraw:7d} → cmp {ncmp:7d} bytes")
    return ncmp



def _recvall(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while n:
        chunk = sock.recv(n)
        if not chunk:
            raise EOFError("socket closed")
        buf.extend(chunk)
        n -= len(chunk)
    return bytes(buf)

def recv_tensor(sock: socket.socket,
                dtype: torch.dtype = torch.float16,
                device: str | torch.device = 'cpu'):
    """
    Returns (kind: bytes, seed: int, tensor: torch.Tensor or torch.LongTensor)
    """
    try:
        header = _recvall(sock, _HEADER.size)
    except EOFError:
        return None, None, None

    kind, seed, nraw, ncmp = _HEADER.unpack(header)
    cmp  = _recvall(sock, ncmp)
    raw  = zstd.ZstdDecompressor().decompress(cmp)

    if len(raw) != nraw:
        raise ValueError("size mismatch")

    if kind == b'P':
        # permutation vector – uint32 (stay on CPU; GPU lacks uint32)
        perm = torch.frombuffer(raw, dtype=torch.uint32).clone()
        return kind, seed, perm
    if kind in (b'Q', b'G'):
        raw  = zstd.ZstdDecompressor().decompress(cmp)
        scale = struct.unpack('<f', raw[:4])[0]
        qvals = torch.frombuffer(raw[4:], dtype=torch.int8).clone().to(device)
        return kind, seed, (scale, qvals)
    if kind == b'Y':
        return kind, seed, torch.frombuffer(cmp, dtype=torch.uint8).clone().to(device)

    # default: float tensor
    tensor = torch.frombuffer(raw, dtype=dtype).clone().to(device)
    return kind, seed, tensor
