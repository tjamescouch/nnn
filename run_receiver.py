"""Receiver: listens for (seed, delta) pairs and reconstructs activation."""
import argparse, socket, time, torch
from .node import SparseDenseLayer
from .mask import prng_mask
from .comms import recv_tensor

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ip', default='0.0.0.0')
    p.add_argument('--port', type=int, default=6006)
    p.add_argument('--keep-p', type=float, default=0.1)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    layer  = SparseDenseLayer(1024, 1024, keep_p=args.keep_p).to(device)
    prev   = torch.zeros(256, 1024, device=device, dtype=torch.float16)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind((args.ip, args.port))
    srv.listen(1)
    conn, addr = srv.accept()
    print('[receiver] connected from', addr)

    try:
    while True:
        seed, delta = recv_tensor(conn, (256, 1024), torch.float16, device)
        if seed is None:          # peer has closed the connection
            print("[receiver] sender finished — shutting down")
            break
        y = prev + delta
        prev = y.detach()
    except Exception as e:
        print('[receiver] closing:', e)
    finally:
        conn.close()

if __name__ == '__main__':
    main()
