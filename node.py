import torch, random
from .mask import prng_mask

class SparseDenseLayer(torch.nn.Module):
    """Dense linear layer that applies a random binary mask to its inputs."""
    def __init__(self, in_features, out_features, keep_p=0.1, dtype=torch.float16):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=dtype)
        self.keep_p = keep_p

    @torch.no_grad()
    def forward(self, x, seed):
        mask = prng_mask(x.shape, self.keep_p, seed, x.device, x.dtype)
        x_hat = x * mask / self.keep_p
        return self.linear(x_hat)
