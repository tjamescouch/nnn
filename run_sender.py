"""
run_sender.py  –  Train-and-stream demo (Fashion-MNIST)
=======================================================
• single 1024-unit sparse layer (see node.py) + ReLU + 10-way head
• two modes:
      baseline  – send dense fp16 activation (kind='D')
      sparse    – send true delta, Bernoulli-masked, scaled by 1/q (kind='S')
• stops when test accuracy ≥ 60 %  and prints wall-clock + total bytes
"""

from __future__ import annotations
import argparse, secrets, socket, time, csv, pathlib
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from .node   import SparseDenseLayer
from .comms  import send_tensor
from .utils.permutation import spectral_perm

# ─────────────────────────────────────  constants
DTYPE      = torch.float16
DEVICE     = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available()
              else "cpu")
BATCH      = 256
N_UNITS    = 1024
WARM_UP    = 256            # batches before first permutation
TARGET_ACC = 0.60

# ─────────────────────────────────────  data
def _to_vec(img: torch.Tensor) -> torch.Tensor:
    """28×28 image → 784-D flat vector (picklable)."""
    return img.view(-1)

def get_loaders(batch: int, workers: int = 2):
    tfm = transforms.Compose([
        transforms.ToTensor(),                       # [0,1]
        transforms.Normalize((0.286,), (0.353,)),    # mean/std Fashion-MNIST
        transforms.Lambda(_to_vec),                  # 28×28 → 784
    ])
    train_ds = datasets.FashionMNIST("data", train=True,  download=True, transform=tfm)
    test_ds  = datasets.FashionMNIST("data", train=False, download=True, transform=tfm)
    return (DataLoader(train_ds, batch_size=batch, shuffle=True,  num_workers=workers, pin_memory=True),
            DataLoader(test_ds,  batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True))

# ─────────────────────────────────────  helper
def bernoulli_mask(shape: tuple[int, ...], p: float, seed: int,
                   device: torch.device | str) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape, p, device=device), generator=g)

# ─────────────────────────────────────  main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True);  ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--mode", choices=["baseline", "sparse"], default="baseline")
    ap.add_argument("--keep-p",   type=float, default=0.10, help="input mask prob p")
    ap.add_argument("--sparse-q", type=float, default=0.10, help="output keep prob q (sparse mode)")
    ap.add_argument("--csv");  args = ap.parse_args()

    # ── network ----------------------------------------------------------------
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args.host, args.port))
    print(f"[sender] connected to {args.host}:{args.port}")

    # ── model ------------------------------------------------------------------
    layer = SparseDenseLayer(784, N_UNITS, keep_p=args.keep_p, dtype=DTYPE).to(DEVICE)
    head  = nn.Linear(N_UNITS, 10, dtype=DTYPE).to(DEVICE)
    opt   = torch.optim.Adam(list(layer.parameters()) + list(head.parameters()), lr=1e-3)

    train_loader, test_loader = get_loaders(BATCH)
    criterion = nn.CrossEntropyLoss()

    # ── logging ----------------------------------------------------------------
    bytes_sent = 0
    csv_writer = None
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        f = open(args.csv, "w", newline="");  csv_writer = csv.writer(f)
        csv_writer.writerow(["step", "raw_bytes", "cmp_bytes"])

    # ── state for true delta ----------------------------------------------------
    prev_act: torch.Tensor | None = None
    acts_buf: list[torch.Tensor]  = []

    t0 = time.time()
    step = 0
    for epoch in range(100):                      # unlikely to need so many
        layer.train(); head.train()
        for xb, yb in train_loader:
            step += 1
            xb = xb.to(DEVICE, dtype=DTYPE);  yb = yb.to(DEVICE)

            # -------- forward --------------------------------------------------
            act  = layer(xb)
            logits = head(F.relu(act))
            loss = criterion(logits, yb)

            # -------- backward -------------------------------------------------
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            # -------- delta to send -------------------------------------------
            if prev_act is None or prev_act.shape[0] != act.shape[0]:
                delta = act.detach()                 # first step or size mismatch
            else:
                delta = (act - prev_act).detach()    # true delta, same batch size
            prev_act = act.detach()

            if args.mode == "sparse":
                seed_out = secrets.randbits(64)
                mask = bernoulli_mask(delta.shape, args.sparse_q, seed_out, DEVICE)
                delta_to_send = (delta * mask) / args.sparse_q
                kind = b'S'; seed_field = seed_out
            else:                                # baseline
                delta_to_send = delta
                kind = b'D'; seed_field = 0

            raw_bytes = delta_to_send.numel() * delta_to_send.element_size()
            cmp_bytes = send_tensor(sock, seed_field,
                                     tensor=delta_to_send.cpu(), kind=kind)
            bytes_sent += cmp_bytes

            if csv_writer:
                csv_writer.writerow([step, raw_bytes, cmp_bytes])

            # -------- permutation after warm-up --------------------------------
            if step <= WARM_UP:
                acts_buf.append(act.detach().cpu())
                if step == WARM_UP:
                    perm = spectral_perm(torch.cat(acts_buf, 0))
                    send_tensor(sock, 0, perm.to(torch.uint32), kind=b'P')
                    layer.permute(perm.to(DEVICE));  head.weight.data[:] = head.weight.data[:, perm]
                    acts_buf.clear()
                    print("[sender] permutation applied")

        # -------- eval ---------------------------------------------------------
        layer.eval(); head.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(DEVICE, dtype=DTYPE);  yb = yb.to(DEVICE)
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

    if csv_writer:  f.close()
    sock.close()

# ───────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
