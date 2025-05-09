"""
run_sender.py  –  Train-and-stream demo (Fashion-MNIST)
=======================================================
• FC-784→1024 sparse layer (input mask keep-p) + ReLU + 10-way head
• Two modes
      baseline  – dense fp16 activations   (kind='D')
      sparse    – Bernoulli-masked deltas (kind='S', keep-q)
• Training runs in fp32 for stable gradients; only the tensor we send is
  cast to fp16.
• Stops when test accuracy ≥ 60 % and prints wall-clock + bytes sent
"""

from __future__ import annotations
import argparse, csv, pathlib, secrets, socket, time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .node import SparseDenseLayer
from .comms import send_tensor
from .utils.permutation import spectral_perm

# ─────────────────────────────────────  constants
DTYPE_TRAIN  = torch.float32   # training precision
DTYPE_SEND   = torch.float16   # bandwidth-friendly stream dtype
DEVICE       = ("cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu")

BATCH      = 256
N_UNITS    = 1024
WARM_UP    = 256               # batches before first permutation
TARGET_ACC = 0.60

# ─────────────────────────────────────  data helpers
def _to_vec(img: torch.Tensor) -> torch.Tensor:
    """28×28 image → 784-D flat vector (picklable)."""
    return img.view(-1)

def get_loaders(batch: int, workers: int = 2):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.286,), (0.353,)),
        transforms.Lambda(_to_vec),
    ])
    train_ds = datasets.FashionMNIST("data", train=True,  download=True, transform=tfm)
    test_ds  = datasets.FashionMNIST("data", train=False, download=True, transform=tfm)
    return (DataLoader(train_ds, batch_size=batch, shuffle=True,
                       num_workers=workers, pin_memory=True),
            DataLoader(test_ds,  batch_size=batch, shuffle=False,
                       num_workers=workers, pin_memory=True))

# ─────────────────────────────────────  mask helper
def bernoulli_mask(shape: tuple[int, ...], p: float, seed: int,
                   device: torch.device | str) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape, p, device=device), generator=g)

# ─────────────────────────────────────  main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--mode", choices=["baseline", "sparse"], default="baseline")
    ap.add_argument("--keep-p",   type=float, default=0.50, help="input mask prob p")
    ap.add_argument("--sparse-q", type=float, default=0.10, help="output keep-prob q (sparse mode)")
    ap.add_argument("--csv")
    args = ap.parse_args()

    # ── connect to receiver ───────────────────────────────────────────────
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args.host, args.port))
    print(f"[sender] connected to {args.host}:{args.port}")

    # ── model (fp32 training) ─────────────────────────────────────────────
    layer = SparseDenseLayer(784, N_UNITS,
                             keep_p=args.keep_p,
                             dtype=DTYPE_TRAIN).to(DEVICE)   # bias=True in class
    head  = nn.Linear(N_UNITS, 10, bias=True, dtype=DTYPE_TRAIN).to(DEVICE)
    opt   = torch.optim.Adam(list(layer.parameters()) + list(head.parameters()), lr=1e-3)

    train_loader, test_loader = get_loaders(BATCH)
    criterion = nn.CrossEntropyLoss()

    # ── logging ───────────────────────────────────────────────────────────
    bytes_sent = 0
    csv_writer = None
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        f = open(args.csv, "w", newline="")
        csv_writer = csv.writer(f)
        csv_writer.writerow(["step", "raw_bytes", "cmp_bytes"])

    # ── state ─────────────────────────────────────────────────────────────
    prev_send: torch.Tensor | None = None      # fp16 tensor used for delta
    acts_buf:  list[torch.Tensor]  = []

    t0   = time.time()
    step = 0
    for epoch in range(100):
        layer.train(); head.train()
        for xb, yb in train_loader:
            step += 1
            xb = xb.to(DEVICE, dtype=DTYPE_TRAIN)
            yb = yb.to(DEVICE)

            # forward / backward in fp32
            act = layer(xb)                       # fp32
            logits = head(F.relu(act))            # fp32
            loss = criterion(logits, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            # -------- prepare tensor for streaming (fp16) -----------------
            act_send = act.detach().to(DTYPE_SEND)

            if prev_send is None or prev_send.shape != act_send.shape:
                delta_send = act_send
            else:
                delta_send = act_send - prev_send
            prev_send = act_send

            # -------- optional sparsification -----------------------------
            if args.mode == "sparse":
                seed_out = secrets.randbits(64)
                mask = bernoulli_mask(delta_send.shape, args.sparse_q, seed_out, DEVICE)
                sparse = (delta_send * mask) / args.sparse_q          # still fp16

                # ① quantise to int8
                scale = sparse.abs().max().float().clamp_min(1e-9) / 127
                qvals = (sparse / scale).round().to(torch.int8)

                cmp_bytes = send_qtensor(sock, seed_out, float(scale), qvals.cpu())
                raw_bytes = sparse.numel() * 1   + 4        # int8 + 4-byte scale
                kind = b'Q'

            else:                # baseline dense fp16
                cmp_bytes = send_tensor(sock, 0, tensor=delta_send.cpu(), kind=b'D')
                raw_bytes = delta_send.numel() * delta_send.element_size()
                kind = b'D'

            raw_bytes = delta_send.numel() * delta_send.element_size()
            cmp_bytes = send_tensor(sock, seed_field,
                                    tensor=delta_send.cpu(), kind=kind)
            bytes_sent += cmp_bytes
            if csv_writer:
                csv_writer.writerow([step, raw_bytes, cmp_bytes])

            # -------- permutation after warm-up ---------------------------
            if step <= WARM_UP:
                acts_buf.append(act.detach().cpu())    # fp32 for co-activation
                if step == WARM_UP:
                    perm = spectral_perm(torch.cat(acts_buf, 0))
                    send_tensor(sock, 0, perm.to(torch.uint32), kind=b'P')
                    layer.permute(perm.to(DEVICE))         # rows only
                    head.weight.data[:] = head.weight.data[:, perm]  # shuffle cols once
                    acts_buf.clear()
                    print("[sender] permutation applied")

        # -------- evaluation ---------------------------------------------
        layer.eval(); head.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(DEVICE, dtype=DTYPE_TRAIN);  yb = yb.to(DEVICE)
                logits = head(F.relu(layer(xb)))
                correct += (logits.argmax(1) == yb).sum().item()
                total   += yb.size(0)

        acc = correct / total
        print(f"[epoch {epoch}] test accuracy {acc*100:5.2f}%")

        if acc >= TARGET_ACC:
            wall = time.time() - t0
            print(f"\n>>> reached {TARGET_ACC*100:.0f}% in {wall:.1f} s  "
                  f"({bytes_sent/1e6:.2f} MB sent)\n")
            break

    if csv_writer:
        f.close()
    sock.close()

# ───────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()