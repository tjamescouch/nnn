"""
Receiver: listens for packets from the sender, applies them to a sparse
layer, and reconstructs the running activations.

Packet kinds
------------
b'D'  – delta-activation tensor  (float16)
b'P'  – permutation vector       (uint32)
"""
from __future__ import annotations
import argparse, socket, torch
from .node  import SparseDenseLayer
from .comms import recv_tensor

DTYPE   = torch.float16
DEVICE  = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
N_UNITS = 1024
BATCH   = 256

# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip",   default="0.0.0.0")
    ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--keep-p", type=float, default=0.10)
    args = ap.parse_args()

    layer = SparseDenseLayer(N_UNITS, N_UNITS,
                             keep_p=args.keep_p,
                             dtype=DTYPE).to(DEVICE)
    prev  : torch.Tensor | None = None     # will be allocated on first delta

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind((args.ip, args.port))
    srv.listen(1)
    conn, addr = srv.accept()
    print("[receiver] connected from", addr)

    try:
        while True:
            kind, seed, tensor = recv_tensor(conn, dtype=DTYPE, device=DEVICE)
            if kind is None:                         # socket closed cleanly
                print("[receiver] sender finished — shutting down")
                break

            if kind == b'P':                         # permutation packet
                perm = tensor.to(dtype=torch.long, device=DEVICE)
                layer.permute(perm)
                if prev is not None:
                    prev = prev.index_select(1, perm)   # keep history aligned
                print("[receiver] permutation applied")
                continue

            # kind == b'D'  – delta tensor
            delta = tensor
            if prev is None:
                prev = torch.zeros_like(delta, device=DEVICE)
            y = prev + delta
            prev = y.detach()                        # carry forward
    except Exception as e:
        print("[receiver] closing:", e)
    finally:
        conn.close()

# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
