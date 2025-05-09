import socket, struct, zlib, numpy as np, torch

# Packet header: 8-byte seed, 4-byte raw length, 4-byte compressed length
HEADER_STRUCT = struct.Struct('!QII')


def send_tensor(sock: socket.socket, seed: int, tensor: torch.Tensor):
    """Send (seed, delta) with fast zlib compression and log sizes."""
    # ---- serialize ---------------------------------------------------------
    raw = tensor.cpu().numpy().tobytes()
    cmp = zlib.compress(raw, level=1)  # fast mode

    # ---- lightweight instrumentation --------------------------------------
    # Prints something like: [send] raw 524288 → cmp 128765 bytes
    print(f"[send] raw {len(raw)} → cmp {len(cmp)} bytes")

    # ---- transmit ----------------------------------------------------------
    sock.sendall(HEADER_STRUCT.pack(seed, len(raw), len(cmp)) + cmp)


def recv_tensor(sock: socket.socket, shape, dtype, device):
    """Receive compressed delta, return (seed, delta_tensor)."""
    header = _recv_all(sock, HEADER_STRUCT.size)
    if not header:
        return None, None  # graceful EOF

    seed, raw_len, cmp_len = HEADER_STRUCT.unpack(header)
    payload = _recv_all(sock, cmp_len)
    if payload is None:
        return None, None

    raw = zlib.decompress(payload)
    if len(raw) != raw_len:
        raise RuntimeError("corrupt payload")

    arr = np.frombuffer(raw, dtype=np.float16).copy().reshape(shape)
    return seed, torch.from_numpy(arr).to(device)


def _recv_all(sock, n: int):
    """Read exactly *n* bytes from *sock* (or return None on EOF)."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)
