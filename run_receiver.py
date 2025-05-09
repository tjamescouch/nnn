"""
run_receiver.py  –  persistent listener
========================================================
• Handles an unlimited sequence of sender sessions without restart.
• Packet kinds:
      b'D'  dense fp16 delta
      b'S'  Bernoulli-masked sparse delta
      b'P'  permutation vector (uint32)
"""

from __future__ import annotations
import argparse, socket, torch
from .node  import SparseDenseLayer
from .comms import recv_tensor

DTYPE   = torch.float16
DEVICE  = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available()
           else "cpu")
N_UNITS = 1024
BATCH   = 256

# ---------------------------------------------------------------------------

def process_stream(conn: socket.socket,
                   layer: SparseDenseLayer,
                   keep_p: float,
                   sparse_q: float) -> None:
    """Handle one sender until it closes the socket."""
    prev: torch.Tensor | None = None

    while True:
        kind, seed, tensor = recv_tensor(conn, dtype=DTYPE, device="cpu")
        if kind is None:            # clean EOF
            print("[receiver] client closed")
            break

        # --- permutation -----------------------------------------------------
        if kind == b'P':
            perm_cpu = tensor.to(torch.long)          # uint32 -> int64
            perm_dev = perm_cpu.to(DEVICE)
            layer.permute(perm_dev)

            if prev is not None and prev.ndim == 2:
                prev = prev.index_select(1, perm_dev)

            print("[receiver] permutation applied (len =", len(perm_cpu), ")")
            continue

        # --- dense delta -----------------------------------------------------
        if kind == b'D':
            delta = tensor.to(DEVICE, non_blocking=True)

        # --- sparse Bernoulli delta -----------------------------------------
        elif kind == b'S':
            delta = tensor.to(DEVICE, non_blocking=True)

        elif kind == b'Q':                                # quantised sparse delta
            scale, qvals = tensor        # tensor is (scale ,float) tuple from comms.py
            delta = (qvals.float() * scale).to(DEVICE)

        else:  # unknown packet
            print("[receiver] warning: unknown packet kind", kind)
            continue

        # apply delta -----------------------------------------------------------------
        if prev is None or prev.shape != delta.shape:        # ← ADD this check
            prev = torch.zeros_like(delta, device=DEVICE)   #   re-align buffer
        prev.add_(delta)

# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip",        default="0.0.0.0")
    ap.add_argument("--port",      type=int, default=6006)
    ap.add_argument("--keep-p",    type=float, default=0.10)
    ap.add_argument("--sparse-q",  type=float, default=0.10)
    args = ap.parse_args()

    layer = SparseDenseLayer(N_UNITS, N_UNITS,
                             keep_p=args.keep_p,
                             dtype=DTYPE).to(DEVICE)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.ip, args.port))
    srv.listen(1)
    print(f"[receiver] listening on {args.ip}:{args.port}  (Ctrl-C to exit)")

    try:
        while True:                           # accept-loop
            conn, addr = srv.accept()
            print("[receiver] connected from", addr)
            try:
                process_stream(conn, layer, args.keep_p, args.sparse_q)
            except Exception as e:
                print("[receiver] connection error:", e)
            finally:
                conn.close()
    except KeyboardInterrupt:
        print("\n[receiver] shutting down")
    finally:
        srv.close()

# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
