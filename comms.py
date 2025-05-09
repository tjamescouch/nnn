"""Very small socket helper for sending seeds and delta tensors.

This is *not* production‑ready networking code—no retries, TLS, or fancy
back‑pressure—but it is enough to prove the seed+delta idea over a LAN.
"""
import socket, struct, io, numpy as np, torch

HEADER_STRUCT = struct.Struct('!QI')  # uint64 seed, uint32 num_bytes

def send_tensor(sock: socket.socket, seed: int, tensor: torch.Tensor):
    data = tensor.cpu().numpy().tobytes()
    header = HEADER_STRUCT.pack(seed, len(data))
    sock.sendall(header + data)

def recv_tensor(sock: socket.socket, shape, dtype, device):
    header = _recv_all(sock, HEADER_STRUCT.size)
    if not header:
        return None, None               # graceful EOF signal
    seed, nbytes = HEADER_STRUCT.unpack(header)
    payload = _recv_all(sock, nbytes)
    if payload is None:                 # peer closed mid-payload
        return None, None
    # 👇  .copy() makes the array writable, silencing the warning
    arr = np.frombuffer(payload, dtype=np.float16).copy().reshape(shape)
    delta = torch.from_numpy(arr).to(device)
    return seed, delta


def _recv_all(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)
