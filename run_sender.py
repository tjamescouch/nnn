"""
run_sender.py – async pipeline, safe permutation
"""

from __future__ import annotations
import argparse, csv as CSV, pathlib, secrets, socket, threading, queue, time
from collections import deque
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .node  import SparseDenseLayer
from .comms import send_tensor, send_qtensor, recv_tensor
from .utils.permutation import spectral_perm

# ─── hyper-params ───────────────────────────────────────────────────────
BATCH, IN_DIM, N_UNITS = 128, 32*16*16, 1024
KEEP_P, SPARSE_Q, WARM_UP = 0.50, 0.05, 200
DTYPE_TRAIN, DTYPE_SEND = torch.float32, torch.float16
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")
CIFAR_MEAN, CIFAR_STD = (0.491,0.482,0.447), (0.247,0.243,0.262)

def make_loader(batch):
    tfm = transforms.Compose([transforms.ToTensor(),
                              transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])
    ds = datasets.CIFAR10("data", True, download=True, transform=tfm)
    return DataLoader(ds, batch, shuffle=True, num_workers=2, pin_memory=True)

class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3,32,3,padding=1)
        self.pool = nn.MaxPool2d(2)
    def forward(self,x): return self.pool(F.relu(self.conv(x))).flatten(1)

def bern_mask(shape,p,seed,device):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape,p,device=device),generator=g)

# ── recv thread ---------------------------------------------------------
def recv_worker(sock, grad_q, perm_q, stop_evt):
    while not stop_evt.is_set():
        kind, _, payload = recv_tensor(sock)
        if kind is None: break
        if kind == b'G': perm_q.put(('grad', payload))
        elif kind == b'P': perm_q.put(('perm', payload))

# ── main ----------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True); ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--mode", choices=["baseline","sparse"], default="sparse")
    ap.add_argument("--csv"); args = ap.parse_args()

    sock = socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    sock.connect((args.host,args.port)); print("connected")

    front = Frontend().to(DEVICE,DTYPE_TRAIN)
    layer = SparseDenseLayer(IN_DIM,N_UNITS,keep_p=KEEP_P,dtype=DTYPE_TRAIN).to(DEVICE)
    opt = torch.optim.Adam(list(front.parameters())+list(layer.parameters()), lr=3e-4)

    loader = make_loader(BATCH)

    q = queue.Queue()
    stop_evt = threading.Event()
    threading.Thread(target=recv_worker, args=(sock,None,q,stop_evt),daemon=True).start()

    csv=None
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        f=open(args.csv,"w",newline=""); csv=CSV.writer(f); csv.writerow(["step","raw","cmp"])

    acts_pending: deque[torch.Tensor] = deque()
    pending_perms: list[torch.Tensor] = []
    step=bytes_sent=0; t0=time.time(); acts_buf=[]; warm_perm=False

    for epoch in range(10):
        ep_t0=time.perf_counter()
        for xb,yb in loader:
            step+=1
            xb=xb.to(DEVICE); yb=yb.to(DEVICE)

            act = layer(front(xb)); act.retain_grad()
            acts_pending.append(act)

            # labels
            send_tensor(sock,0,yb.cpu().to(torch.uint8),kind=b'Y')

            # activations
            if args.mode=="baseline":
                raw=act.numel()*2
                cmp=send_tensor(sock,0,act.detach().to(DTYPE_SEND).cpu(),kind=b'D')
            else:
                a16=act.detach().to(DTYPE_SEND)
                seed=secrets.randbits(64)
                mask=bern_mask(a16.shape,SPARSE_Q,seed,DEVICE).to(DTYPE_SEND)
                sparse=(a16*mask)/SPARSE_Q
                scale=sparse.abs().max().float().clamp_min(1e-8)/127
                qvals=(sparse/scale).round().to(torch.int8)
                raw=qvals.numel()+4
                cmp=send_qtensor(sock,seed,float(scale),qvals.cpu())
            bytes_sent+=cmp
            if csv: csv.writerow([step,raw,cmp])

            # warm-up permutation
            if args.mode=="sparse" and not warm_perm and step<=WARM_UP:
                acts_buf.append(act.detach().cpu())
                if step==WARM_UP:
                    perm=spectral_perm(torch.cat(acts_buf,0))
                    send_tensor(sock,0,perm.to(torch.uint32),kind=b'P')
                    warm_perm=True; acts_buf.clear()

            # ── process any incoming packets
            while not q.empty():
                tag,payload=q.get_nowait()
                if tag=='perm':
                    pending_perms.append(payload.to(torch.long).to(DEVICE))
                else:  # grad
                    if not acts_pending: continue
                    scale,qvals=payload
                    grad=(qvals.float()*scale).to(DEVICE)
                    grad=grad.view(grad.numel()//N_UNITS,N_UNITS)
                    acts_pending.popleft().backward(grad)

                    if not acts_pending and pending_perms:
                        layer.permute(pending_perms[-1]); pending_perms.clear()
                    opt.step(); opt.zero_grad(set_to_none=True)

        print(f"[sender] epoch {epoch} time {time.perf_counter()-ep_t0:.2f}s")

    stop_evt.set(); sock.close()
    if csv: f.close()
    print(f"sent {bytes_sent/1e6:.2f} MB in {time.time()-t0:.1f}s")

if __name__=="__main__":
    main()
