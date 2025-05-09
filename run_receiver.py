"""
run_receiver.py  –  SPLIT-TRAIN back-half
========================================
Listens for packets:
  'D' dense fp16 activations
  'Q' sparse int8 activations
  'Y' uint8 labels              (one per sample)
  'P' permutation vector
Sends back:
  'G' sparse int8 gradients (scale + int8 body)
"""

from __future__ import annotations
import argparse, secrets, socket, time
import torch, torch.nn as nn, torch.nn.functional as F

from .comms import recv_tensor, send_qtensor
from .utils.permutation import spectral_perm
from .node import SparseDenseLayer  # for bernoulli helper

# ─── hyper-params ───────────────────────────────────────────────────────
BATCH       = 128
IN_DIM      = 1024
SPARSE_Q    = 0.05
DTYPE_SEND  = torch.float16
DEVICE      = ("cuda" if torch.cuda.is_available()
               else "mps" if torch.backends.mps.is_available()
               else "cpu")

def bern_mask(shape, p, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape, p, device=device), generator=g)

# ─── receiver main ──────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=6006)
    args = ap.parse_args()

    # head + optimiser
    head = nn.Linear(IN_DIM, 10, bias=True, dtype=torch.float32).to(DEVICE)
    opt  = torch.optim.Adam(head.parameters(), lr=3e-4)
    crit = nn.CrossEntropyLoss()

    # accuracy counters
    correct = total = seen = epoch = 0
    BATCHES_PER_EPOCH = 50_000 // BATCH
    epoch_t0 = time.perf_counter()

    last_labels = None  # will be filled by 'Y'

    # network
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind((args.ip, args.port)); srv.listen(1)
    conn, addr = srv.accept(); print("receiver connected from", addr)

    try:
        while True:
            kind, seed, payload = recv_tensor(conn)
            if kind is None:
                break  # socket closed

            # ─── permutation packet ───────────────────────────────────
            if kind == b'P':
                perm = payload.to(torch.long).to(DEVICE)
                head.weight.data.copy_(head.weight.data[:, perm])
                continue

            # ─── labels packet ────────────────────────────────────────
            if kind == b'Y':
                last_labels = payload.long().to(DEVICE)
                continue

            # ─── activation packets ──────────────────────────────────
            if kind == b'D':
                batch = payload.numel() // IN_DIM
                act = (payload.to(torch.float32)
                       .view(batch, IN_DIM)
                       .to(DEVICE)
                       .requires_grad_())

            elif kind == b'Q':
                scale, qvals = payload
                batch = qvals.numel() // IN_DIM
                act = (qvals.float() * scale).to(DEVICE).view(batch, IN_DIM).requires_grad_()

            else:
                print("unknown kind", kind); break

            # require labels
            if last_labels is None or last_labels.shape[0] != act.shape[0]:
                print("label/activation mismatch"); break

            # ─── forward + backward through head ─────────────────────
            logits = head(act)
            loss   = crit(logits, last_labels)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            # accuracy
            correct += (logits.argmax(1) == last_labels).sum().item()
            total   += last_labels.size(0)
            seen    += 1
            if seen == BATCHES_PER_EPOCH:
                print(f"[receiver] epoch {epoch}  acc {correct/total*100:5.2f}%  "
                      f"time {time.perf_counter()-epoch_t0:.2f}s")
                correct = total = seen = 0
                epoch   += 1

            # ─── build gradient to send back ─────────────────────────
            grad = act.grad.detach().to(DTYPE_SEND)
            seed_g = secrets.randbits(64)
            GRAD_Q = 0.30            # ← try 0.30 first; you can tune later
            mask = bern_mask(grad.shape, GRAD_Q, seed_g, DEVICE).to(DTYPE_SEND)
            sparse = (grad * mask) / SPARSE_Q
            scale_g = sparse.abs().max().float().clamp_min(1e-8) / 127
            qvals_g = (sparse / scale_g).round().to(torch.int8)
            send_qtensor(conn, seed_g, float(scale_g), qvals_g.cpu(), kind=b'G')

    finally:
        conn.close(); srv.close()

if __name__ == "__main__":
    main()
