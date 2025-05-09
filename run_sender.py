"""
run_sender.py  –  Asynchronous pipeline with safe permutation
=============================================================
main thread : forward → send Y + Q/D, keep activation refs
recv thread : socket → queues of  (grad)  and  (perm)
main thread : whenever a grad for the oldest pending activation arrives,
              runs backward + optimiser step
              if no pending activations, applies the latest queued perm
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

# ─── hyper-parameters ───────────────────────────────────────────────────
BATCH        = 128
IN_DIM       = 32 * 16 * 16
N_UNITS      = 1024
KEEP_P       = 0.50
SPARSE_Q     = 0.05
WARM_UP      = 200

DTYPE_TRAIN, DTYPE_SEND = torch.float32, torch.float16
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")

CIFAR_MEAN, CIFAR_STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

# ─── dataset loader (shuffle = True) ────────────────────────────────────
def make_loader(batch: int):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    ds = datasets.CIFAR10("data", train=True, download=True, transform=tfm)
    return DataLoader(ds, batch, shuffle=True, num_workers=2, pin_memory=True)

# ─── simple CNN frontend ────────────────────────────────────────────────
class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
    def forward(self, x):                      # 3×32×32 → 32×16×16 → flat 8192
        return self.pool(F.relu(self.conv(x))).flatten(1)

def bern_mask(shape, p, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.bernoulli(torch.full(shape, p, device=device), generator=g)

# ─── background recv thread ─────────────────────────────────────────────
def recv_worker(sock: socket.socket,
                grad_q: queue.Queue,
                perm_q: queue.Queue,
                stop_evt: threading.Event):
    while not stop_evt.is_set():
        kind, _, payload = recv_tensor(sock)
        if kind is None:
            break
        if kind == b'G':
            grad_q.put(payload)
        elif kind == b'P':
            perm_q.put(payload)

# ─── main ───────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--mode", choices=["baseline", "sparse"], default="sparse")
    ap.add_argument("--csv")
    args = ap.parse_args()

    # ── network ---------------------------------------------------------
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args.host, args.port))
    print("connected")

    # ── model -----------------------------------------------------------
    front = Frontend().to(DEVICE, DTYPE_TRAIN)
    layer = SparseDenseLayer(IN_DIM, N_UNITS, keep_p=KEEP_P,
                             dtype=DTYPE_TRAIN).to(DEVICE)
    opt = torch.optim.Adam(list(front.parameters()) +
                           list(layer.parameters()), lr=3e-4)

    loader = make_loader(BATCH)

    # ── async queues & thread ------------------------------------------
    grad_q: queue.Queue = queue.Queue()
    perm_q: queue.Queue = queue.Queue()
    stop_evt = threading.Event()
    threading.Thread(target=recv_worker,
                     args=(sock, grad_q, perm_q, stop_evt),
                     daemon=True).start()

    # ── logging ---------------------------------------------------------
    csv = None
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        f = open(args.csv, "w", newline="")
        csv = CSV.writer(f)
        csv.writerow(["step", "raw", "cmp"])

    # ── run -------------------------------------------------------------
    acts_pending: deque[torch.Tensor] = deque()
    pending_perms: list[torch.Tensor] = []      # apply when queue empty
    bytes_sent = step = 0
    t0 = time.time()
    acts_buf: list[torch.Tensor] = []
    warm_perm_sent = False

    for epoch in range(10):
        ep_t0 = time.perf_counter()
        for xb, yb in loader:
            step += 1
            xb = xb.to(DEVICE);  yb = yb.to(DEVICE)

            # forward
            act = layer(front(xb));  act.retain_grad()
            acts_pending.append(act)

            # send labels first
            send_tensor(sock, 0, yb.cpu().to(torch.uint8), kind=b'Y')

            # send activations
            if args.mode == "baseline":
                raw = act.numel() * act.element_size()
                cmp = send_tensor(sock, 0,
                                  act.detach().to(DTYPE_SEND).cpu(), kind=b'D')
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

            # warm-up permutation (sparse)
            if args.mode == "sparse" and not warm_perm_sent and step <= WARM_UP:
                acts_buf.append(act.detach().cpu())
                if step == WARM_UP:
                    perm = spectral_perm(torch.cat(acts_buf, 0))
                    send_tensor(sock, 0, perm.to(torch.uint32), kind=b'P')
                    warm_perm_sent = True
                    acts_buf.clear()

            # ── enqueue any newly arrived perms ------------------------
            while not perm_q.empty():
                pending_perms.append(perm_q.get_nowait().to(torch.long).to(DEVICE))

            # ── process one gradient if available ----------------------
            if acts_pending and not grad_q.empty():
                scale, qvals = grad_q.get_nowait()
                grad_flat = (qvals.float() * scale).to(DEVICE)
                grad = grad_flat.view(grad_flat.numel() // N_UNITS, N_UNITS)

                oldest_act = acts_pending.popleft()
                oldest_act.backward(grad)
                opt.step();  opt.zero_grad(set_to_none=True)

                # safe point: apply latest perm if queue empty
                if not acts_pending and pending_perms:
                    latest = pending_perms[-1]
                    layer.permute(latest)
                    pending_perms.clear()

        print(f"[sender] epoch {epoch} time {time.perf_counter()-ep_t0:.2f}s")

    # ── teardown --------------------------------------------------------
    stop_evt.set(); sock.close()
    if csv: f.close()
    print(f"sent {bytes_sent/1e6:.2f} MB in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
