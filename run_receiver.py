"""Receiver: reconstructs activations streamed by run_sender.

Understands the new packet header (kind | seed | nraw | ncmp | data).
For now we support two kinds:
    b"D" – delta‑activations (default path).
    b"P" – permutation vector (uint32 array) – placeholder for future.
"""

import argparse, socket, torch

from .comms import recv_tensor
from .node   import SparseDenseLayer

# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16
BATCH  = 256
FEATURES = 1024

# ---------------------------------------------------------------------------

def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--host", default="0.0.0.0")
    pa.add_argument("--port", type=int, default=6006)
    pa.add_argument("--keep-p", type=float, default=0.1)
    args = pa.parse_args()

    layer = SparseDenseLayer(FEATURES, FEATURES, keep_p=args.keep_p, dtype=DTYPE).to(DEVICE)
    prev  = torch.zeros(BATCH, FEATURES, dtype=DTYPE, device=DEVICE)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    conn, addr = srv.accept()
    print("[receiver] connected from", addr)

    try:
        while True:
            kind, seed, tensor = recv_tensor(conn, dtype=DTYPE, device=DEVICE)
            if kind is None:            # graceful EOF
                print("[receiver] sender closed")
                break
            if kind == b"D":
                delta = tensor.to(DEVICE)
                prev  = prev + delta
            elif kind == b"P":
                perm = tensor.long()
                layer.permute(perm)
                prev = prev[:, perm]
            else:
                print("[receiver] unknown packet kind", kind)
                break
    except Exception as e:
        print("[receiver] error:", e)
    finally:
        conn.close()

if __name__ == "__main__":
    main()
