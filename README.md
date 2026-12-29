# nnn – seed‑only sparse training demo

> [!WARNING]
> **Experimental Research Archive — Nothing Is Proven Here.** This repository contains early, exploratory prototypes shared strictly for curiosity and historical context. No mathematical, empirical, or production claims are proven or guaranteed, and the code is not actively maintained.

This mini‑project shows how two machines can train / run a neural network
layer while exchanging **only** a RNG seed plus the **delta** of activations
(seed + Δ) instead of full tensors.

* `run_sender.py` — generates random inputs, computes a sparse‑masked dense
  layer, sends `(seed, Δ)` to the peer.
* `run_receiver.py` — listens on a TCP port, reconstructs the activation
  using the same seed, and updates its local state.

## Quick start (same machine)

```bash
# one terminal
python -m nnn.run_receiver --port 6006

# second terminal
python -m nnn.run_sender   --ip 127.0.0.1 --port 6006 --steps 50
```

Use `--ip` to point the sender at another LAN machine.

## Requirements

* Python ≥ 3.9  
* PyTorch ≥ 2.1 (`pip install torch`)  
* NumPy

The code auto‑detects CUDA; otherwise it falls back to MPS.
