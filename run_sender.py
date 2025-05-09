"""
run_sender.py  –  SPLIT-TRAIN (frontend)  ──► CIFAR-10
======================================================
Sender holds:
    • Conv(3→32) + ReLU + 2×2 Pool  →  8 192-dim vec
    • SparseDenseLayer(8 192→1 024, keep-p)
Receiver holds head + loss and returns ∂L/∂aₖ as kind 'G'.

Packet kinds
------------
'D'  dense fp16 activations              (baseline)
'Q'  Bernoulli-masked int8 activations   (sparse)
'P'  permutation vector (sparse, once)
'G'  Bernoulli-masked int8 gradients     (receiver → sender)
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
BATCH, IN_DIM, N_UNITS = 128, 32*16*16, 1024
KEEP_P, WARM_UP, SPARSE_Q = 0.50, 200, 0.05
TARGET_ACC = 0.60

DTYPE_TRAIN, DTYPE_SEND = torch.float32, torch.float16
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")

CIFAR_MEAN, CIFAR_STD = (0.491,0.482,0.447), (0.247,0.243,0.262)

# ─── data (shuffle=False keeps sender/receiver in lock-step) ─────────────
def loaders(batch):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    tr = datasets.CIFAR10("data", True,  download=True, transform=tfm)
    te = datasets.CIFAR10("data", False, download=True, transform=tfm)
    return (DataLoader(tr,batch,shuffle=False,num_workers=2,pin_memory=True),
            DataLoader(te,batch,shuffle=False,num_workers=2,pin_memory=True))

# ─── model pieces ────────────────────────────────────────────────────────
class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3,32,3,padding=1)
        self.pool = nn.MaxPool2d(2)
    def forward(self,x): return self.pool(F.relu(self.conv(x))).flatten(1)

def bern_mask(shape,p,seed,device):
    g=torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape,p,device=device),generator=g)

# ─── main ────────────────────────────────────────────────────────────────
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--host",required=True); ap.add_argument("--port",type=int,default=6006)
    ap.add_argument("--mode",choices=["baseline","sparse"],default="sparse")
    ap.add_argument("--csv"); args=ap.parse_args()

    sock=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    sock.connect((args.host,args.port)); print("connected")

    front=Frontend().to(DEVICE,DTYPE_TRAIN)
    layer=SparseDenseLayer(IN_DIM,N_UNITS,keep_p=KEEP_P,dtype=DTYPE_TRAIN).to(DEVICE)
    opt=torch.optim.Adam(list(front.parameters())+list(layer.parameters()),lr=3e-4)

    train_loader,test_loader=loaders(BATCH)

    csv=None
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True,exist_ok=True)
        f=open(args.csv,"w",newline=""); csv=CSV.writer(f); csv.writerow(["step","raw","cmp"])

    acts_buf=[]; perm_applied=False; pending_perm=None
    t0=time.time(); bytes_sent=step=0
    for epoch in range(40):
        epoch_t0 = time.perf_counter()
        front.train(); layer.train()
        for xb,yb in train_loader:
            step+=1
            xb=xb.to(DEVICE); yb=yb.to(DEVICE)

            a = layer(front(xb)); a.retain_grad()

            # ── send activations ───────────────────────────────────────
            if args.mode=="baseline":
                raw=a.numel()*a.element_size()
                cmp=send_tensor(sock,0,a.detach().to(DTYPE_SEND).cpu(),kind=b'D')
            else:
                a16=a.detach().to(DTYPE_SEND)
                seed=secrets.randbits(64)
                mask=bern_mask(a16.shape,SPARSE_Q,seed,DEVICE).to(DTYPE_SEND)
                sparse=(a16*mask)/SPARSE_Q
                scale=sparse.abs().max().float().clamp_min(1e-8)/127
                qvals=(sparse/scale).round().to(torch.int8)
                raw=qvals.numel()+4
                cmp=send_qtensor(sock,seed,float(scale),qvals.cpu())
            bytes_sent+=cmp
            if csv: csv.writerow([step,raw,cmp])

            # ── warm-up permutation (sparse only) ─────────────────────
            if args.mode=="sparse" and not perm_applied and step<=WARM_UP:
                acts_buf.append(a.detach().cpu())
                if step==WARM_UP:
                    perm=spectral_perm(torch.cat(acts_buf,0))
                    send_tensor(sock,0,perm.to(torch.uint32),kind=b'P')
                    pending_perm=perm.to(DEVICE)          # apply later
                    acts_buf.clear(); perm_applied=True

            # ── wait for gradient or permutation packets ──────────────
            while True:
                kind, _, payload = recv_tensor(sock)
                if kind == b'P':
                    pending_perm = payload.to(torch.long).to(DEVICE)
                    continue
                if kind == b'G':
                    scale,qvals=payload; break

            # reshape grad, run backward & step
            grad_flat=(qvals.float()*scale).to(DEVICE)
            batch=grad_flat.numel()//N_UNITS
            grad=grad_flat.view(batch,N_UNITS)
            a.backward(grad); opt.step(); opt.zero_grad(set_to_none=True)

            # ── apply any pending permutation AFTER backward ──────────
            if pending_perm is not None:
                layer.permute(pending_perm)
                pending_perm=None

        print(f"[sender] epoch {epoch} time {(time.perf_counter()-epoch_t0):.2f}s")

        # --- quick local accuracy (optional sanity) -------------------
        front.eval(); layer.eval()
        correct=total=0
        with torch.no_grad():
            for xb,yb in test_loader:
                xb=xb.to(DEVICE); yb=yb.to(DEVICE)
                logits=layer(front(xb))
                correct+=(logits.argmax(1)==yb).sum().item(); total+=yb.size(0)
        print(f"[epoch {epoch}] dummy top-1 {(correct/total)*100:5.2f}%")
        if epoch==1: break                       # stop early; accuracy meaningless
    

    if csv: f.close()
    sock.close()
    print(f"sent {bytes_sent/1e6:.2f} MB in {time.time()-t0:.1f}s")

if __name__=="__main__":
    main()