"""
run_receiver.py  –  SPLIT-TRAIN back-half with micro-batch accumulation
=====================================================================
Accumulates ACCUM_STEPS mini-batches, runs one forward/backward, then
sends a gradient packet per original mini-batch.

Packets
  Y  labels  (uint8)
  D/Q activations
  P  permutation
  G  gradients  (scale + int8)  back to sender
"""

from __future__ import annotations
import argparse, secrets, socket, time
import torch, torch.nn as nn, torch.nn.functional as F
from .comms import recv_tensor, send_qtensor
from .node  import SparseDenseLayer           # bernoulli helper

# ─── hyper-params ──────────────────────────────────────────────────────
BATCH          = 128
IN_DIM         = 1024
ACCUM_STEPS    = 4          # micro-batch factor
GRAD_Q         = 0.30       # keep-prob for gradients only
DTYPE_SEND     = torch.float16
DEVICE         = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")

def bern_mask(shape, p, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape, p, device=device), generator=g)

# ─── main ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=6006)
    args = ap.parse_args()

    head = nn.Linear(IN_DIM, 10, bias=True, dtype=torch.float32).to(DEVICE)
    opt  = torch.optim.Adam(head.parameters(), lr=3e-4)
    crit = nn.CrossEntropyLoss()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind((args.ip, args.port)); srv.listen(1)
    conn, addr = srv.accept(); print("receiver connected from", addr)

    # accuracy counters
    correct = total = seen = epoch = 0
    BATCHES_PER_EPOCH = 50_000 // BATCH
    epoch_t0 = time.perf_counter()

    # micro-batch buffers
    acts_buf:  list[torch.Tensor] = []
    labs_buf:  list[torch.Tensor] = []
    seeds_buf: list[int]          = []

    try:
        while True:
            kind, seed, payload = recv_tensor(conn)
            if kind is None:
                break

            # permutation -------------------------------------------------------
            if kind == b'P':
                perm = payload.to(torch.long).to(DEVICE)
                head.weight.data.copy_(head.weight.data[:, perm])
                continue

            # labels ------------------------------------------------------------
            if kind == b'Y':
                labs_buf.append(payload.long().to(DEVICE))
                seeds_buf.append(seed)
                continue

            # activations -------------------------------------------------------
            if kind == b'D':
                batch = payload.numel() // IN_DIM
                act = (payload.to(torch.float32)
                       .view(batch, IN_DIM)
                       .to(DEVICE)
                       .requires_grad_())
            elif kind == b'Q':
                scale, qvals = payload
                batch = qvals.numel() // IN_DIM
                act = (qvals.float()*scale).to(DEVICE).view(batch, IN_DIM).requires_grad_()
            else:
                print("unknown kind", kind); break

            act.retain_grad()          # ensure .grad is populated
            acts_buf.append(act)

            # — run big pass when K micro-batches collected —
            if len(acts_buf) == ACCUM_STEPS and len(labs_buf) == ACCUM_STEPS:
                big_act = torch.cat(acts_buf, 0)        # concat only for fwd
                big_lab = torch.cat(labs_buf, 0)

                logits = head(big_act)
                loss   = crit(logits, big_lab)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                # accuracy
                correct += (logits.argmax(1) == big_lab).sum().item()
                total   += big_lab.size(0)
                seen    += ACCUM_STEPS
                if seen >= BATCHES_PER_EPOCH:
                    print(f"[receiver] epoch {epoch}  acc {correct/total*100:5.2f}%  "
                          f"time {time.perf_counter()-epoch_t0:.2f}s")
                    correct = total = seen = 0
                    epoch   += 1
                    epoch_t0 = time.perf_counter()

                # gather per-batch grads and send back --------------------------
                big_grad = torch.cat([a.grad.detach() for a in acts_buf], 0).to(DTYPE_SEND)
                offset = 0
                for act, seed_g in zip(acts_buf, seeds_buf):
                    sz   = act.shape[0]
                    grad = big_grad[offset:offset+sz];  offset += sz

                    mask   = bern_mask(grad.shape, GRAD_Q, seed_g, DEVICE).to(DTYPE_SEND)
                    sparse = (grad * mask) / GRAD_Q
                    scale  = sparse.abs().max().float().clamp_min(1e-8) / 127
                    qvals  = (sparse / scale).round().to(torch.int8)
                    send_qtensor(conn, seed_g, float(scale), qvals.cpu(), kind=b'G')

                acts_buf.clear(); labs_buf.clear(); seeds_buf.clear()

    finally:
        conn.close(); srv.close()

if __name__ == "__main__":
    main()