"""
run_receiver.py  –  SPLIT-TRAIN (back-half)
===========================================

• Listens for packets:
      'D'  dense fp16 activations
      'Q'  Bernoulli-masked int8 activations
      'P'  permutation vector (once, sparse mode)
• Runs head + loss locally, computes ∂L/∂a_k
• Sends gradient back as
      'G'  Bernoulli-masked int8 gradient  (scale + int8 body)

DataLoader uses *shuffle=False* so it stays in lock-step with the sender.
"""

from __future__ import annotations
import argparse, secrets, socket, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time

from .node  import SparseDenseLayer   # just for bernoulli helper
from .comms import recv_tensor, send_qtensor
from .utils.permutation import spectral_perm     # needed to permute columns

# ─── hyper-params & globals ──────────────────────────────────────────────
BATCH       = 128
IN_DIM      = 1024            # matches sender’s sparse layer output
SPARSE_Q    = 0.05
DTYPE_SEND  = torch.float16
DEVICE      = ("cuda" if torch.cuda.is_available()
               else "mps" if torch.backends.mps.is_available()
               else "cpu")

CIFAR_MEAN, CIFAR_STD = (0.491,0.482,0.447), (0.247,0.243,0.262)

def loaders(batch):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    tr = datasets.CIFAR10("data", True,  download=True, transform=tfm)
    return DataLoader(tr, batch, shuffle=False, num_workers=2, pin_memory=True)

def bern_mask(shape, p, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape, p, device=device), generator=g)

# ─── receiver main ───────────────────────────────────────────────────────
def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--ip", default="0.0.0.0")
    pa.add_argument("--port", type=int, default=6006)
    args = pa.parse_args()

    # head + loss
    layer = nn.Linear(IN_DIM, 10, bias=True, dtype=torch.float32).to(DEVICE)
    opt   = torch.optim.Adam(layer.parameters(), lr=3e-4)
    crit  = nn.CrossEntropyLoss()

    # ----- accuracy counters -------------------------------------------------
    correct = total = batch_seen = 0
    BATCHES_PER_EPOCH = 50_000 // BATCH    # CIFAR-10 train set size / batch
    epoch_t0 = time.perf_counter()
    epoch_idx = 0


    dl = loaders(BATCH)                 # shuffle=False

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind((args.ip, args.port)); srv.listen(1)
    conn, addr = srv.accept(); print("receiver connected from", addr)

    perm_applied = False
    batch_iter   = iter(dl)

    try:
        while True:
            # ── recv activation packet (blocks) ─────────────────────────
            kind, seed, payload = recv_tensor(conn)
            if kind is None: break                      # clean shutdown

            if kind == b'P':                            # permutation
                perm = payload.to(torch.long).to(DEVICE)
                layer.weight.data.copy_(layer.weight.data[:, perm])
                perm_applied = True
                continue

            if kind == b'D':                          # dense fp16
                batch = payload.numel() // IN_DIM
                act = (payload.to(torch.float32)                # ← cast to fp32
                       .view(batch, IN_DIM)
                       .to(DEVICE)
                       .requires_grad_())
                       
            if kind == b'Y':
                last_labels = payload.long().to(DEVICE)
                continue

            elif kind == b'Q':                        # sparse int-8
                scale, qvals = payload
                batch = qvals.numel() // IN_DIM
                act = (qvals.float() * scale).to(DEVICE).view(batch, IN_DIM).requires_grad_()
            else:
                print("unknown kind", kind); break

            # ── get matching labels (shuffle=False keeps lock-step) ────
            try:
                xb, yb = next(batch_iter)
            except StopIteration:
                batch_iter = iter(dl); xb, yb = next(batch_iter)
            yb = yb.to(DEVICE)

            # ── forward + backward through head only ───────────────────
            logits = layer(act)
            loss   = crit(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            # accumulate accuracy
            correct += (logits.argmax(1) == yb).sum().item()
            total   += yb.size(0)
            batch_seen += 1

            if batch_seen == BATCHES_PER_EPOCH:
                elapsed = time.perf_counter() - epoch_t0
                print(f"[receiver] epoch {epoch_idx}  acc {correct/total*100:5.2f}%  "
                    f"time {elapsed:.2f}s")
                # reset counters
                correct = total = batch_seen = 0
                epoch_idx += 1
                #epoch_t0 = time.perf_counter()

            grad = act.grad.detach().to(DTYPE_SEND)     # fp16 grad

            # ── sparsify + quantise gradient, send back ────────────────
            seed_g = secrets.randbits(64)
            mask = bern_mask(grad.shape, SPARSE_Q, seed_g, DEVICE).to(DTYPE_SEND)
            sparse = (grad * mask) / SPARSE_Q
            scale_g = sparse.abs().max().float().clamp_min(1e-8) / 127
            qvals_g = (sparse / scale_g).round().to(torch.int8)

            send_qtensor(conn, seed_g, float(scale_g), qvals_g.cpu(), kind=b'G')

    finally:
        conn.close(); srv.close()

if __name__ == "__main__":
    main()