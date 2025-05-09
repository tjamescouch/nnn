import socket, struct, pickle, time, csv, os
import torch, torch.nn.functional as F
from collections import deque

from comms import send_tensor
from node import SparseDenseLayer
from mask import prng_mask

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
KEEP_P      = 0.10     # keep‑prob for masking
INPUT_DIM   = 4096
BATCH_SIZE  = 128
LR          = 1e-3
STEPS       = 10_000
ACT_BUFFER  = 10_000   # number of activation vectors to keep for reordering

HOST, PORT  = "127.0.0.1", 6000
CSV_LOG     = "traffic_log.csv"

# ----------------------------------------------------------------------------
# Networking helpers
# ----------------------------------------------------------------------------

def connect_receiver():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((HOST, PORT))
    return sock

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    # Layer + optimiser
    layer = SparseDenseLayer(INPUT_DIM, INPUT_DIM, keep_p=KEEP_P).to(DEVICE)
    opt   = torch.optim.Adam(layer.parameters(), lr=LR)

    # Storage for activations (rolling window)
    acts_buf = deque(maxlen=ACT_BUFFER)

    # Networking
    sock = connect_receiver()

    # Traffic CSV header
    if not os.path.exists(CSV_LOG):
        with open(CSV_LOG, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "raw_bytes", "cmp_bytes", "latency_ms"])

    rng = torch.Generator()
    rng.manual_seed(0)

    start_time = time.time()
    for step in range(1, STEPS + 1):
        # --------------------------- forward -----------------------------
        x = torch.randn(BATCH_SIZE, INPUT_DIM, generator=rng, device=DEVICE)
        mask = prng_mask(x.shape, KEEP_P, seed=step, device=DEVICE)
        x_masked = x * mask
        y = layer(x_masked)

        # Store activations for later permutation analysis
        acts_buf.append(y.detach().cpu().to(torch.float16))

        # Dummy loss = L2 norm to encourage non‑zero deltas
        loss = F.mse_loss(y, torch.zeros_like(y))
        opt.zero_grad()
        loss.backward()
        opt.step()

        # ----------------------- networking -----------------------------
        sent_t0 = time.time()
        raw, cmp = send_tensor(sock, step, y)  # returns raw & cmp bytes
        latency_ms = (time.time() - sent_t0) * 1000.0

        # CSV append
        with open(CSV_LOG, "a", newline="") as f:
            csv.writer(f).writerow([step, len(raw), len(cmp), f"{latency_ms:.1f}"])

        # Progress print every 100 steps
        if step % 100 == 0:
            rate = step / (time.time() - start_time)
            print(f"[step {step:>6}] loss {loss.item():.4e} | {rate:.1f} steps/s")

    sock.close()

if __name__ == "__main__":
    main()
