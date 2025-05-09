"""Example sender script: generates toy data, trains locally, and
transmits (seed, delta) to a peer over TCP.
"""
import argparse, socket, random, time
import torch, numpy as np
from .node import SparseDenseLayer
from .comms import send_tensor

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ip',   default='127.0.0.1')
    p.add_argument('--port', type=int, default=6006)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--keep-p', type=float, default=0.1)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    layer  = SparseDenseLayer(1024, 1024, keep_p=args.keep_p).to(device)
    prev   = torch.zeros(256, 1024, device=device, dtype=torch.float16)

    sock = socket.create_connection((args.ip, args.port))
    print('[sender] connected')

    for step in range(args.steps):
        seed  = random.randint(0, 2**32-1)
        x     = torch.randn(256, 1024, device=device, dtype=torch.float16)
        y     = layer(x, seed)
        delta = y - prev
        prev  = y.detach()

        send_tensor(sock, seed, delta)
        if step % 10 == 0:
            print(f'[sender] step {step}')

    sock.close()

if __name__ == '__main__':
    main()
