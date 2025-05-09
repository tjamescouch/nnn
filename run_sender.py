"""
run_sender.py  –  Asynchronous gradient receive (pipeline)
==========================================================
• main thread:  forward pass → send Y + Q/D
• recv thread:  non-blocking socket → queue of (grad | perm)
• main thread:  whenever a grad for the oldest pending activation
  appears, runs backward + step, then discards the activation.
"""

from __future__ import annotations
import argparse, csv as CSV, pathlib, secrets, socket, threading, queue, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from collections import deque

from .node  import SparseDenseLayer
from .comms import send_tensor, send_qtensor, recv_tensor
from .utils.permutation import spectral_perm

# ─── constants ──────────────────────────────────────────────────────────
BATCH       = 128
IN_DIM      = 32*16*16
N_UNITS     = 1024
KEEP_P      = 0.5
SPARSE_Q    = 0.05
WARM_UP     = 200

DTYPE_TRAIN, DTYPE_SEND = torch.float32, torch.float16
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")

CIFAR_MEAN, CIFAR_STD = (0.491,0.482,0.447), (0.247,0.243,0.262)

# ─── dataset helper (shuffle=True) ──────────────────────────────────────
def train_loader(batch):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    ds = datasets.CIFAR10("data", train=True, download=True, transform=tfm)
    return DataLoader(ds, batch, shuffle=True, num_workers=2, pin_memory=True)

# ─── model pieces ───────────────────────────────────────────────────────
class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
    def forward(self,x): return self.pool(F.relu(self.conv(x))).flatten(1)

def bern_mask(shape, p, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape, p, device=device), generator=g)

# ─── receiver thread ----------------------------------------------------
def recv_worker(sock: socket.socket,
                grad_q: queue.Queue,
                perm_q: queue.Queue,
                stop_flag: threading.Event):
    while not stop_flag.is_set():
        kind, _, payload = recv_tensor(sock)
        if kind is None: break
        if kind == b'P':
            perm_q.put(payload)
        elif kind == b'G':
            grad_q.put(payload)

# ─── main ───────────────────────────────────────────────────────────────
def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("--host", required=True); pa.add_argument("--port", type=int, default=6006)
    pa.add_argument("--mode", choices=["baseline","sparse"], default="sparse")
    pa.add_argument("--csv"); args = pa.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args.host, args.port)); print("connected")

    front = Frontend().to(DEVICE, DTYPE_TRAIN)
    layer = SparseDenseLayer(IN_DIM, N_UNITS, keep_p=KEEP_P, dtype=DTYPE_TRAIN).to(DEVICE)
    opt   = torch.optim.Adam(list(front.parameters())+list(layer.parameters()), lr=3e-4)

    loader = train_loader(BATCH)

    # async queues
    grad_q: queue.Queue = queue.Queue()
    perm_q: queue.Queue = queue.Queue()
    stop_evt = threading.Event()
    threading.Thread(target=recv_worker,
                     args=(sock, grad_q, perm_q, stop_evt),
                     daemon=True).start()

    csv=None
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        f=open(args.csv,"w",newline=""); csv=CSV.writer(f); csv.writerow(["step","raw","cmp"])

    acts_pending: deque[torch.Tensor] = deque()
    bytes_sent = step = 0
    acts_buf   = []
    perm_sent  = False
    run_t0 = time.time()

    for epoch in range(10):
        ep_t0=time.perf_counter()
        for xb,yb in loader:
            step+=1
            xb=xb.to(DEVICE); yb=yb.to(DEVICE)

            act = layer(front(xb)); act.retain_grad()
            acts_pending.append(act)

            # send labels first
            send_tensor(sock, 0, yb.cpu().to(torch.uint8), kind=b'Y')

            # send activations
            if args.mode=="baseline":
                raw=act.numel()*act.element_size()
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

            # warm-up permutation (sparse)
            if args.mode=="sparse" and not perm_sent and step<=WARM_UP:
                acts_buf.append(act.detach().cpu())
                if step==WARM_UP:
                    perm=spectral_perm(torch.cat(acts_buf,0))
                    send_tensor(sock,0,perm.to(torch.uint32),kind=b'P')
                    perm_sent=True; acts_buf.clear()

            # ── try to apply incoming permutations immediately
            while not perm_q.empty():
                perm = perm_q.get_nowait().to(torch.long).to(DEVICE)
                layer.permute(perm)

            # ── check if a grad for the oldest act has arrived
            if not grad_q.empty() and acts_pending:
                scale,qvals = grad_q.get_nowait()
                grad_flat=(qvals.float()*scale).to(DEVICE)
                grad = grad_flat.view(grad_flat.numel()//N_UNITS, N_UNITS)

                oldest_act = acts_pending.popleft()
                oldest_act.backward(grad)
                opt.step(); opt.zero_grad(set_to_none=True)

        print(f"[sender] epoch {epoch} time {time.perf_counter()-ep_t0:.2f}s")

    stop_evt.set(); sock.close()
    if csv: f.close()
    print(f"sent {bytes_sent/1e6:.2f} MB in {time.time()-run_t0:.1f}s")

if __name__=="__main__":
    main()
