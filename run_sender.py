"""
run_sender.py  –  CIFAR-10 streamer with TWO pipelines
======================================================
1. Permutation worker  (GPU matmul + CPU RCM)
2. Send worker         (CPU int8→zstd + socket.sendall)

Main thread keeps stepping the GPU, enqueuing jobs.
"""

from __future__ import annotations
import argparse, csv as CSV, pathlib, secrets, socket, time, threading, queue, struct
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .node   import SparseDenseLayer
from .comms  import send_tensor, send_qtensor
from .utils.permutation import spectral_perm

# ───────────────────────────── constants ────────────────────────────────
DTYPE_TRAIN = torch.float32
DTYPE_SEND  = torch.float16
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")

BATCH     = 128
N_UNITS   = 1024
IN_DIM    = 32 * 16 * 16
WARM_UP   = 200
TARGET_ACC = 0.60

CIFAR_MEAN = (0.491, 0.482, 0.447)
CIFAR_STD  = (0.247, 0.243, 0.262)

# ─────────────────────────── data loaders ───────────────────────────────
def _loaders(batch, workers=2):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    tr = datasets.CIFAR10("data", True,  download=True, transform=tfm)
    te = datasets.CIFAR10("data", False, download=True, transform=tfm)
    return (DataLoader(tr, batch_size=batch, shuffle=True,
                       num_workers=workers, pin_memory=True),
            DataLoader(te, batch_size=batch, shuffle=False,
                       num_workers=workers, pin_memory=True))

# ─────────────────────────── model pieces ───────────────────────────────
class Frontend(nn.Module):
    """Conv → ReLU → MaxPool:  [B,3,32,32] → [B,8192]"""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, 3, padding=1)   # weights live here
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv(x)))          # use the registered modules
        return x.flatten(1)                          # B × 8192

def bern_mask(shape, p, seed, device):
    g=torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape,p,device=device),generator=g)

# ───────────── permutation worker (GPU matmul + CPU RCM) ────────────────
def perm_worker(job_q: queue.Queue, res_q: queue.Queue):
    while True:
        acts_cpu = job_q.get()
        if acts_cpu is None: break
        C = (acts_cpu.to(DEVICE).t() @ acts_cpu.to(DEVICE)).cpu()
        perm = spectral_perm(C)
        res_q.put(perm)
        job_q.task_done()

# ───────────── send / compress worker  (CPU zstd + socket) ──────────────
def sender_worker(send_q: queue.Queue, counter: list[int]):
    while True:
        pkt = send_q.get()
        if pkt is None: break
        kind, args = pkt
        if kind == 'Q':
            bytes_sent = send_qtensor(*args)
        else:                      # 'D'
            bytes_sent = send_tensor(*args)
        counter[0] += bytes_sent
        send_q.task_done()

# ───────────────────────────── main ─────────────────────────────────────
def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--host", required=True); pa.add_argument("--port", type=int, default=6006)
    pa.add_argument("--mode", choices=["baseline","sparse"], default="sparse")
    pa.add_argument("--keep-p", type=float, default=0.5)
    pa.add_argument("--sparse-q", type=float, default=0.05)
    pa.add_argument("--csv"); args = pa.parse_args()

    sock=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    sock.connect((args.host,args.port))
    print(f"[sender] connected to {args.host}:{args.port}")

    front=Frontend().to(DEVICE,DTYPE_TRAIN)
    layer=SparseDenseLayer(IN_DIM,N_UNITS,keep_p=args.keep_p,
                           dtype=DTYPE_TRAIN).to(DEVICE)
    head =nn.Linear(N_UNITS,10,bias=True,dtype=DTYPE_TRAIN).to(DEVICE)
    opt  =torch.optim.Adam(list(front.parameters())+
                           list(layer.parameters())+
                           list(head.parameters()), lr=3e-4)

    train_loader,test_loader=_loaders(BATCH)
    crit=torch.nn.CrossEntropyLoss()

    # queues & workers
    perm_jobs, perm_results = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
    threading.Thread(target=perm_worker,args=(perm_jobs,perm_results),
                     daemon=True).start()

    send_q=queue.Queue(maxsize=2); bytes_counter=[0]
    threading.Thread(target=sender_worker,args=(send_q,bytes_counter),
                     daemon=True).start()

    # logging
    csv=None
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True,exist_ok=True)
        f=open(args.csv,"w",newline=""); csv=CSV.writer(f); csv.writerow(["step","raw","cmp"])

    prev_send=None; acts_buf=[]; step=0; t0=time.time(); perm_applied=False
    for epoch in range(40):
        for xb,yb in train_loader:
            step+=1
            xb=xb.to(DEVICE); yb=yb.to(DEVICE)

            act = layer(front(xb))
            loss=crit(head(F.relu(act)),yb)

            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            # build delta
            act16=act.detach().to(DTYPE_SEND)
            delta = act16 if prev_send is None or prev_send.shape!=act16.shape \
                   else act16-prev_send
            prev_send=act16

            # sparse & quantise OR dense
            if args.mode=="sparse":
                seed=secrets.randbits(64)
                mask=bern_mask(delta.shape,args.sparse_q,seed,DEVICE).to(DTYPE_SEND)
                sparse=(delta*mask)/args.sparse_q
                scale=sparse.abs().max().float().clamp_min(1e-8)/127
                qvals=(sparse/scale).round().to(torch.int8)
                raw=qvals.numel()+4
                send_q.put(('Q',(sock,seed,float(scale),qvals.cpu())))
            else:
                raw=delta.numel()*delta.element_size()
                send_q.put(('D',(sock,0,delta.cpu(),b'D')))

            if csv: csv.writerow([step,raw,None])

            # enqueue permutation job after warm-up
            if step<=WARM_UP and args.mode=="sparse":
                acts_buf.append(act.detach().cpu())
                if step==WARM_UP:
                    perm_jobs.put(torch.cat(acts_buf,0))
                    acts_buf.clear()
                    print("[sender] permutation job queued")

            # apply ready permutation non-blocking
            if not perm_applied and not perm_results.empty():
                perm=perm_results.get_nowait()
                send_q.put(('D',(sock,0,perm.to(torch.uint32),b'P')))
                layer.permute(perm.to(DEVICE))
                head.weight.data.copy_(head.weight.data[:,perm])
                perm_applied=True
                print("[sender] permutation applied (async)")

        # evaluation
        front.eval(); layer.eval(); head.eval()
        correct=total=0
        with torch.no_grad():
            for xb,yb in test_loader:
                xb=xb.to(DEVICE); yb=yb.to(DEVICE)
                logits=head(F.relu(layer(front(xb))))
                correct+=(logits.argmax(1)==yb).sum().item(); total+=yb.size(0)
        acc=correct/total; print(f"[epoch {epoch}] acc {acc*100:5.2f}%")
        if acc>=TARGET_ACC:
            send_q.join()   # wait all packets flushed
            wall=time.time()-t0
            print(f"\n>>> 60% in {wall:.1f}s  ({bytes_counter[0]/1e6:.2f} MB sent)\n")
            break

    if csv: f.close()
    perm_jobs.put(None); send_q.put(None)
    sock.close()

if __name__=="__main__": main()