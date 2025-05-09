"""
Sender: generates masked inputs, forwards through one sparse layer,
transmits the delta-activations, and—after a warm-up phase—broadcasts a
permutation that clusters co-activating neurons.

Steps
-----
1. Collect `WARM_UP` batches of activations locally.
2. Compute permutation with utils.permutation.spectral_perm().
3. Send a one-off packet (kind b'P') carrying that permutation.
4. Apply the permutation to *this* layer so sender/receiver stay aligned.
5. Keep training / streaming deltas; size prints show the compression gain.
"""
from __future__ import annotations
import argparse, socket, csv, time, pathlib
import torch
from .comms import send_tensor
from .node  import SparseDenseLayer
from .mask  import prng_mask                                   # still used inside layer
from .utils.permutation import spectral_perm                   # NEW

DTYPE   = torch.float16
DEVICE  = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
BATCH   = 256
N_UNITS = 1024
WARM_UP = 256      # number of batches to collect before computing permutation

# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, default=6006)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--keep-p", type=float, default=0.10)
    p.add_argument("--csv", help="optional log file")
    args = p.parse_args()

    layer  = SparseDenseLayer(N_UNITS, N_UNITS,
                              keep_p=args.keep_p,
                              dtype=DTYPE).to(DEVICE)

    # ---------------------------------------------------------------------
    # networking
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args.host, args.port))
    print(f"[sender] connected to {args.host}:{args.port}")

    # ---------------------------------------------------------------------
    # optional CSV logging
    csv_writer = None
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        csv_file   = open(args.csv, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["step", "raw_bytes", "cmp_bytes"])

    # ---------------------------------------------------------------------
    acts_buf: list[torch.Tensor] = []   # for permutation
    for step in range(1, args.steps + 1):
        x = torch.randn(BATCH, N_UNITS, device=DEVICE, dtype=DTYPE)
        delta = layer(x).detach().cpu()                       # [B, N]

        # ------------------------------------------------ send delta packet
        send_tensor(sock, seed=0, tensor=delta)               # kind defaults to b'D'

        # optional CSV
        if csv_writer:
            csv_writer.writerow([step, delta.numel() * delta.element_size(), None])  # cmp filled by receiver

        # ------------------------------------------------ collect activations
        if step <= WARM_UP:
            acts_buf.append(delta)
            if step == WARM_UP:
                # ------------ compute & broadcast permutation -------------
                acts   = torch.cat(acts_buf, dim=0)           # [WARM_UP*B, N]
                perm   = spectral_perm(acts)                  # LongTensor
                perm_u32 = perm.to(torch.uint32)

                send_tensor(sock, seed=0, tensor=perm_u32, kind=b'P')
                layer.permute(perm.to(DEVICE))
                acts_buf.clear()
                print("[sender] permutation broadcast & applied")

    # ---------------------------------------------------------------------
    if csv_writer:
        csv_file.close()
    sock.shutdown(socket.SHUT_RDWR)
    sock.close()
    print("[sender] done")

# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
