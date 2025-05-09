import argparse, socket, time

import torch

from .comms import send_tensor
from .node   import SparseDenseLayer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16                  # <‑‑ keep weights & inputs consistent
FEATURES = 1024                         # synthetic layer width
BS       = 32                           # batch size per step
KEEP_P   = 0.10                         # fraction of inputs kept (mask)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def gen_batch(batch_size: int, features: int):
    """Return a random input batch."""
    return torch.randn(batch_size, features, device=DEVICE, dtype=DTYPE)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()

    # network init – single sparse dense layer
    layer = SparseDenseLayer(FEATURES, FEATURES, keep_p=KEEP_P, dtype=DTYPE).to(DEVICE)

    # connect to receiver
    sock = socket.create_connection((args.host, args.port))
    print(f"[sender] connected to {args.host}:{args.port}")

    for step in range(args.steps):
        x      = gen_batch(BS, FEATURES)
        delta  = layer(x).detach().cpu()   # tensor to transmit (float16)

        # seed is 0 for now – we’re not transmitting deterministic masks yet
        send_tensor(sock, seed=0, tensor=delta)
        time.sleep(0.01)  # tiny pause so prints are readable

    sock.close()
    print("[sender] done")


if __name__ == "__main__":
    main()
