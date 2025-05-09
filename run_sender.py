import argparse, socket, csv, os, time
from collections import deque

import torch
import torch.nn.functional as F

from .comms import send_tensor
from .node   import SparseDenseLayer
from .mask   import prng_mask

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FEATURES = 1024  # width of the synthetic layer we stream

# ---------------------------------------------------------------------------
# Helper to emit CSV rows lazily so we can compare baselines later
# ---------------------------------------------------------------------------
class CSVLogger:
    def __init__(self, path):
        self.file = None
        self.writer = None
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.file   = open(path, "w", newline="")
            self.writer = csv.writer(self.file)
            self.writer.writerow(["step", "raw", "cmp"])

    def log(self, step: int, raw: int, cmp_: int):
        if self.writer:
            self.writer.writerow([step, raw, cmp_])
            self.file.flush()

    def close(self):
        if self.file:
            self.file.close()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="receiver IP")
    ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--csv",   default="logs/baseline.csv")
    ap.add_argument("--p",     type=float, default=0.10, help="keep probability")
    args = ap.parse_args()

    sock = socket.create_connection((args.host, args.port))
    layer = SparseDenseLayer(FEATURES, FEATURES, keep_p=args.p).to(DEVICE)

    csvlog = CSVLogger(args.csv)

    gen = torch.Generator(device=DEVICE)

    for step in range(args.steps):
        # -------------------------------------------------------------------
        # 1. synthetic input + mask (deterministic by `step` seed)
        # -------------------------------------------------------------------
        gen.manual_seed(step)
        x = torch.randn(1, FEATURES, generator=gen, device=DEVICE, dtype=torch.float16)
        m = prng_mask(x.shape, args.p, seed=step, device=DEVICE, dtype=x.dtype)
        x = x * m

        # 2. forward pass & delta   (here delta = activation for demo)
        delta = layer(x).detach().cpu()

        # 3. send              ---------------------------------------------
        raw_len, cmp_len = send_tensor(sock, seed=step, tensor=delta)
        csvlog.log(step, raw_len, cmp_len)

    csvlog.close()
    sock.close()


if __name__ == "__main__":
    main()
