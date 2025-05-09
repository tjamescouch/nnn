"""
run_sender.py  –  CIFAR-10 split-train frontend
==============================================
Sender layers:
    Conv(3→32) 3×3 + ReLU + 2×2 MaxPool → 8192
    SparseDenseLayer(8192→1024, keep-p)

Packets
-------
Y  uint8 labels                       → receiver
D  dense fp16 activations (baseline)  → receiver
Q  sparse int8 activations (sparse)   → receiver
P  permutation vector (once)          → receiver
G  sparse int8 gradients              ← receiver
"""

from __future__ import annotations
import argparse, csv as CSV, pathlib, secrets, socket, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .node   import SparseDenseLayer
from .comms  import send_tensor, send_qtensor, recv_tensor
from .utils.permutation import spectral_perm

# ─── hyper-params ───────────────────────────────────────────────────────
BATCH       = 128
IN_DIM      = 32 * 16 * 16
N_UNITS     = 1024
KEEP_P      = 0.50
SPARSE_Q    = 0.05
WARM_UP     = 200

DTYPE_TRAIN, DTYPE_SEND = torch.float32, torch.float16
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")

CIFAR_MEAN, CIFAR_STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

# ─── data loader helper ────────────────────────────────────────────────
def train_loader(batch, *, shuffle: bool):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    ds = datasets.CIFAR10("data", train=True, download=True, transform=tfm)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle,
                      num_workers=2, pin_memory=True)

# ─── model pieces ───────────────────────────────────────────────────────
class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
    def forward(self, x): return self.pool(F.relu(self.conv(x))).flatten(1)

def bern_mask(shape, p, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape, p, device=device), generator=g)

# ─── main ───────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True);  ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--mode", choices=["baseline", "sparse"], default="sparse")
    ap.add_argument("--csv"); args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args.host, args.port)); print("connected")

    front = Frontend().to(DEVICE, DTYPE_TRAIN)
    layer = SparseDenseLayer(IN_DIM, N_UNITS, keep_p=KEEP_P, dtype=DTYPE_TRAIN).to(DEVICE)
    opt   = torch.optim.Adam(list(front.parameters())+list(layer.parameters()), lr=3e-4)

    loader = train_loader(BATCH, shuffle=True)

    csv = None
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        f = open(args.csv, "w", newline="");  csv = CSV.writer(f); csv.writerow(["step","raw","cmp"])

    acts_buf, pending_perm = [], None
    bytes_sent = step = 0
    run_t0 = time.time()

    for epoch in range(40):
        epoch_t0 = time.perf_counter()
        for xb, yb in loader:
            step += 1
            xb = xb.to(DEVICE);  yb = yb.to(DEVICE)

            act = layer(front(xb));  act.retain_grad()

            # ── send labels first ────────────────────────────────────
            send_tensor(sock, 0, yb.cpu().to(torch.uint8), kind=b'Y')

            # ── send activations ─────────────────────────────────────
            if args.mode == "baseline":
                raw = act.numel() * act.element_size()
                cmp = send_tensor(sock, 0, act.detach().to(DTYPE_SEND).cpu(), kind=b'D')
            else:
                a16  = act.detach().to(DTYPE_SEND)
                seed = secrets.randbits(64)
                mask = bern_mask(a16.shape, SPARSE_Q, seed, DEVICE).to(DTYPE_SEND)
                sparse = (a16 * mask) / SPARSE_Q
                scale  = sparse.abs().max().float().clamp_min(1e-8) / 127
                qvals  = (sparse / scale).round().to(torch.int8)
                raw    = qvals.numel() + 4
                cmp    = send_qtensor(sock, seed, float(scale), qvals.cpu())
            bytes_sent += cmp
            if csv: csv.writerow([step, raw, cmp])

            # ── warm-up permutation (sparse mode) ────────────────────
            if args.mode == "sparse" and step <= WARM_UP:
                acts_buf.append(act.detach().cpu())
                if step == WARM_UP:
                    perm = spectral_perm(torch.cat(acts_buf, 0))
                    send_tensor(sock, 0, perm.to(torch.uint32), kind=b'P')
                    pending_perm = perm.to(DEVICE)   # apply after backward
                    acts_buf.clear()

            # ── wait for gradient / permutation packets ─────────────
            while True:
                kind, _, payload = recv_tensor(sock)
                if kind == b'P':
                    pending_perm = payload.to(torch.long).to(DEVICE)
                    continue
                if kind == b'G':
                    scale, qvals = payload;  break

            grad_flat = (qvals.float() * scale).to(DEVICE)
            grad = grad_flat.view(grad_flat.numel() // N_UNITS, N_UNITS)

            act.backward(grad)
            opt.step();  opt.zero_grad(set_to_none=True)

            if pending_perm is not None:            # safe after backward
                layer.permute(pending_perm);  pending_perm = None

        print(f"[sender] epoch {epoch} time {time.perf_counter()-epoch_t0:.2f}s")

    if csv: f.close()
    sock.close()
    print(f"sent {bytes_sent/1e6:.2f} MB in {time.time()-run_t0:.1f}s")

if __name__ == "__main__":
    main()
