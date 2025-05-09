import struct, socket, torch
import zstandard as zstd

# ---------------------------------------------------------------------
# Packet header: | kind (1B) | seed (8B) | nraw (4B) | ncmp (4B) |
_HEADER = struct.Struct('!cQII')

# ───────────────────────────  SENDERS  ───────────────────────────────
def send_tensor(sock: socket.socket,
                seed: int,
                tensor: torch.Tensor,
                kind: bytes = b'D',
                level: int = 3) -> int:
    """
    Generic tensor sender (dense fp16, permutation, labels …)
    """
    raw = tensor.cpu().numpy().tobytes()
    cmp = zstd.ZstdCompressor(level=level).compress(raw)
    header = _HEADER.pack(kind, seed, len(raw), len(cmp))
    sock.sendall(header + cmp)
    print(f"[send] raw {len(raw):7d} → cmp {len(cmp):7d} bytes")
    return len(cmp)

def send_qtensor(sock: socket.socket,
                 seed: int,
                 scale: float,
                 qvals: torch.Tensor,
                 kind: bytes = b'Q') -> int:
    """
    Quantised tensor sender. Payload = f32 scale (little-endian) + int8 values.
    """
    assert qvals.dtype == torch.int8 and qvals.is_contiguous()
    raw = struct.pack('<f', scale) + qvals.cpu().numpy().tobytes()
    cmp = zstd.ZstdCompressor(level=3).compress(raw)
    header = _HEADER.pack(kind, seed, len(raw), len(cmp))
    sock.sendall(header + cmp)
    print(f"[send {kind.decode()}] raw {len(raw):7d} → cmp {len(cmp):7d} bytes")
    return len(cmp)

# ───────────────────────────  RECEIVER  ──────────────────────────────
def _recvall(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while n:
        chunk = sock.recv(n)
        if not chunk:
            raise EOFError("socket closed")
        buf.extend(chunk); n -= len(chunk)
    return bytes(buf)

def recv_tensor(sock: socket.socket,
                dtype: torch.dtype = torch.float16,
                device: str | torch.device = 'cpu'):
    """
    Returns (kind: bytes, seed: int,
             payload: Tensor | (scale, qvals Tensor) )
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

    # ── permutation vector -------------------------------------------------
    if kind == b'P':
        perm = torch.frombuffer(raw, dtype=torch.uint32).clone()  # stay on CPU
        return kind, seed, perm

    # ── quantised ints (activations or grads) ------------------------------
    if kind in (b'Q', b'G'):
        scale = struct.unpack('<f', raw[:4])[0]
        qvals = torch.frombuffer(raw[4:], dtype=torch.int8).clone().to(device)
        return kind, seed, (scale, qvals)

    # ── labels (uint8) ------------------------------------------------------
    if kind == b'Y':
        labels = torch.frombuffer(raw, dtype=torch.uint8).clone().to(device)
        return kind, seed, labels

    # ── dense fp16 / fp32 tensor -------------------------------------------
    tensor = torch.frombuffer(raw, dtype=dtype).clone().to(device)
    return kind, seed, tensor
