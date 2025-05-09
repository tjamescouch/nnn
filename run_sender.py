"""
run_sender.py  –  SPLIT-TRAIN (frontend)  ──► CIFAR-10
======================================================
Sender holds:
    • Conv(3→32) + ReLU + 2×2 Pool  →  8 192-dim
    • SparseDenseLayer(8 192→1 024, keep-p)
Receiver will hold the head + loss and send back ∂L/∂aₖ.

Packets
-------
kind 'D' : dense fp16 activations   (baseline mode)
kind 'Q' : Bernoulli-masked int8 activations (sparse mode)
kind 'P' : permutation vector (sparse mode, once)
kind 'G' : Bernoulli-masked int8 **gradients**  (receiver → sender)
"""

from __future__ import annotations
import argparse, csv as CSV, pathlib, secrets, socket, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .node   import SparseDenseLayer
from .comms  import send_tensor, send_qtensor, recv_tensor
from .utils.permutation import spectral_perm

# ─── hyper-params & constants ────────────────────────────────────────────
BATCH      = 128
IN_DIM     = 32 * 16 * 16        # 8 192 after pool
N_UNITS    = 1024
KEEP_P     = 0.50
WARM_UP    = 200
SPARSE_Q   = 0.05
TARGET_ACC = 0.60

DTYPE_TRAIN = torch.float32
DTYPE_SEND  = torch.float16
DEVICE      = ("cuda" if torch.cuda.is_available()
               else "mps" if torch.backends.mps.is_available()
               else "cpu")

CIFAR_MEAN, CIFAR_STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

# ─── data loaders (shuffle=False so sender & receiver stay in lock-step) ─
def loaders(batch):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    tr = datasets.CIFAR10("data", True,  download=True, transform=tfm)
    te = datasets.CIFAR10("data", False, download=True, transform=tfm)
    return (DataLoader(tr, batch, shuffle=False, num_workers=2, pin_memory=True),
            DataLoader(te, batch, shuffle=False, num_workers=2, pin_memory=True))

# ─── model pieces ─────────────────────────────────────────────────────────
class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
    def forward(self, x):
        return self.pool(F.relu(self.conv(x))).flatten(1)

def bern_mask(shape, p, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape, p, device=device), generator=g)

# ─── main ────────────────────────────────────────────────────────────────
def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--host", required=True); pa.add_argument("--port", type=int, default=6006)
    pa.add_argument("--mode", choices=["baseline","sparse"], default="sparse")
    pa.add_argument("--csv"); args = pa.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args.host, args.port))
    print(f"[sender] connected to {args.host}:{args.port}")

    front = Frontend().to(DEVICE, DTYPE_TRAIN)
    layer = SparseDenseLayer(IN_DIM, N_UNITS, keep_p=KEEP_P, dtype=DTYPE_TRAIN).to(DEVICE)
    opt   = torch.optim.Adam(list(front.parameters()) + list(layer.parameters()), lr=3e-4)

    train_loader, test_loader = loaders(BATCH)

    csv = None
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        f = open(args.csv, "w", newline=""); csv = CSV.writer(f); csv.writerow(["step","raw","cmp"])

    # warm-up buffer for sparse mode
    acts_buf = []
    perm_applied = False

    t0 = time.time(); bytes_sent = 0; step = 0
    for epoch in range(40):
        front.train(); layer.train()
        for xb, yb in train_loader:
            step += 1
            xb = xb.to(DEVICE);  yb = yb.to(DEVICE)

            a = layer(front(xb))            # keep graph for backward
            a.retain_grad()                 # need gradient later

            # ── send activations ───────────────────────────────────────
            if args.mode == "baseline":
                raw = a.numel() * a.element_size()
                cmp = send_tensor(sock, 0, a.detach().to(DTYPE_SEND).cpu(), kind=b'D')
            else:  # sparse
                a16 = a.detach().to(DTYPE_SEND)
                seed = secrets.randbits(64)
                mask = bern_mask(a16.shape, SPARSE_Q, seed, DEVICE).to(DTYPE_SEND)
                sparse = (a16 * mask) / SPARSE_Q
                scale = sparse.abs().max().float().clamp_min(1e-8) / 127
                qvals = (sparse / scale).round().to(torch.int8)
                raw = qvals.numel() + 4
                cmp = send_qtensor(sock, seed, float(scale), qvals.cpu())
            bytes_sent += cmp
            if csv: csv.writerow([step, raw, cmp])

            # ── warm-up collection for sparse permutation ──────────────
            if args.mode == "sparse" and not perm_applied:
                if step <= WARM_UP:
                    acts_buf.append(a.detach().cpu())
                    if step == WARM_UP:
                        perm = spectral_perm(torch.cat(acts_buf, 0))
                        send_tensor(sock, 0, perm.to(torch.uint32), kind=b'P')
                        layer.permute(perm.to(DEVICE))
                        acts_buf.clear(); perm_applied = True
                        print("[sender] permutation sent & applied")

            # ── receive gradient packet, run backward, step optimiser ──
            kind, seed, payload = recv_tensor(sock)     # blocks until 'G'
            assert kind == b'G', f"expected 'G', got {kind}"
            scale, qvals = payload
            grad = (qvals.float() * scale).to(DEVICE)
            a.backward(grad)             # propagate through sender layers
            opt.step()
            opt.zero_grad(set_to_none=True)

        # --- evaluation (local)  ---------------------------------------
        front.eval(); layer.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(DEVICE); yb = yb.to(DEVICE)
                logits = layer(front(xb))  # receiver does loss, sender just sanity-checks
                correct += (logits.argmax(1) == yb).sum().item(); total += yb.size(0)
        acc = correct / total
        print(f"[epoch {epoch}] sender-side top-1 {acc*100:5.2f}%")
        if acc >= TARGET_ACC: break   # just a sanity exit

    if csv: f.close()
    sock.close()
    wall = time.time() - t0
    print(f"\n>>> Done in {wall:.1f} s, sent {bytes_sent/1e6:.2f} MB\n")

if __name__ == "__main__":
    main()