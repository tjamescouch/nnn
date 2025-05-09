"""
run_sender.py  –  Train-and-stream demo with 8-bit quantised deltas
===================================================================
• FC-784→1024 sparse layer (input mask keep-p) + ReLU + 10-way head
• Modes
      baseline  – dense fp16 activations   (kind='D')
      sparse    – Bernoulli q-mask, int8 quantised (kind='Q')
• Training runs in fp32; only the transmitted tensor is fp16 / int8.
"""

from __future__ import annotations
import argparse, csv, pathlib, secrets, socket, time, struct

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .node   import SparseDenseLayer
from .comms  import send_tensor, send_qtensor        # ← NEW helper imported
from .utils.permutation import spectral_perm

# ─────────────────────────────────────  constants
DTYPE_TRAIN  = torch.float32
DTYPE_SEND   = torch.float16
DEVICE       = ("cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu")

BATCH      = 256
N_UNITS    = 1024
WARM_UP    = 256
TARGET_ACC = 0.60

# ─────────────────────────────────────  data
def _to_vec(img: torch.Tensor) -> torch.Tensor: return img.view(-1)

def get_loaders(batch: int, workers: int = 2):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.286,), (0.353,)),
        transforms.Lambda(_to_vec),
    ])
    train = datasets.FashionMNIST("data", train=True,  download=True, transform=tfm)
    test  = datasets.FashionMNIST("data", train=False, download=True, transform=tfm)
    return (DataLoader(train, batch_size=batch, shuffle=True,
                       num_workers=workers, pin_memory=True),
            DataLoader(test,  batch_size=batch, shuffle=False,
                       num_workers=workers, pin_memory=True))

# ─────────────────────────────────────  mask helper
def bernoulli_mask(shape, p, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape, p, device=device), generator=g)

# ─────────────────────────────────────  main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True); ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--mode", choices=["baseline", "sparse"], default="sparse")
    ap.add_argument("--keep-p",   type=float, default=0.50)
    ap.add_argument("--sparse-q", type=float, default=0.05)
    ap.add_argument("--csv"); args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args.host, args.port))
    print(f"[sender] connected to {args.host}:{args.port}")

    layer = SparseDenseLayer(784, N_UNITS, keep_p=args.keep_p,
                             dtype=DTYPE_TRAIN).to(DEVICE)
    head  = nn.Linear(N_UNITS, 10, bias=True, dtype=DTYPE_TRAIN).to(DEVICE)
    opt   = torch.optim.Adam(list(layer.parameters())+list(head.parameters()), lr=1e-3)

    train_loader, test_loader = get_loaders(BATCH)
    criterion = nn.CrossEntropyLoss()

    bytes_sent = 0
    csv_writer = None
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        f = open(args.csv, "w", newline=""); csv_writer = csv.writer(f)
        csv_writer.writerow(["step","raw","cmp"])

    prev_send = None               # fp16 tensor for delta calc
    acts_buf  = []
    t0=time.time(); step=0
    for epoch in range(99):
        layer.train(); head.train()
        for xb,yb in train_loader:
            step+=1
            xb=xb.to(DEVICE,DTYPE_TRAIN); yb=yb.to(DEVICE)

            act=layer(xb)
            logits=head(F.relu(act)); loss=criterion(logits,yb)

            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            act_fp16=act.detach().to(DTYPE_SEND)
            delta   = act_fp16 if prev_send is None or prev_send.shape!=act_fp16.shape \
                     else act_fp16-prev_send
            prev_send=act_fp16

            # ── transmit ──────────────────────────────────────────────
            if args.mode=="sparse":
                seed=secrets.randbits(64)
                mask=bernoulli_mask(delta.shape,args.sparse_q,seed,DEVICE).to(DTYPE_SEND)
                sparse=(delta*mask)/args.sparse_q        # unbiased fp16

                scale=sparse.abs().max().float().clamp_min(1e-9)/127
                qvals=(sparse/scale).round().to(torch.int8)

                raw_bytes = qvals.numel()+4              # int8 + scale
                cmp_bytes=send_qtensor(sock,seed,float(scale),qvals.cpu())
            else:                                        # dense baseline
                raw_bytes = delta.numel()*delta.element_size()
                cmp_bytes = send_tensor(sock,0,delta.cpu(),kind=b'D')

            bytes_sent+=cmp_bytes
            if csv_writer: csv_writer.writerow([step,raw_bytes,cmp_bytes])

            # permutation once
            if step<=WARM_UP:
                acts_buf.append(act.detach().cpu())
                if step==WARM_UP:
                    perm=spectral_perm(torch.cat(acts_buf,0))
                    send_tensor(sock,0,perm.to(torch.uint32),kind=b'P')
                    layer.permute(perm.to(DEVICE))
                    head.weight.data[:]=head.weight.data[:,perm]
                    acts_buf.clear(); print("[sender] permutation applied")

        # evaluation -----------------------------------------------------
        layer.eval(); head.eval(); correct=total=0
        with torch.no_grad():
            for xb,yb in test_loader:
                xb=xb.to(DEVICE,DTYPE_TRAIN); yb=yb.to(DEVICE)
                logits=head(F.relu(layer(xb)))
                correct+=(logits.argmax(1)==yb).sum().item(); total+=yb.size(0)
        acc=correct/total; print(f"[epoch {epoch}] test acc {acc*100:5.2f}%")
        if acc>=0.60:
            wall=time.time()-t0
            print(f"\n>>> 60% in {wall:.1f}s  ({bytes_sent/1e6:.2f} MB sent)\n"); break

    if csv_writer: f.close(); sock.close()

if __name__=="__main__": main()